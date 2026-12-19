// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * libonnxruntime_ane.so: an ONNX Runtime plugin execution provider for the Apple Neural Engine,
 * through libane. ONNX Runtime 1.24 or later loads it (RegisterExecutionProviderLibrary); its EP
 * is "AneExecutionProvider" on an NPU device of its own, as ONNX Runtime finds no PCI identity
 * for apple-ane's node.
 *
 * It runs EPContext nodes (domain com.microsoft) whose source is "ane": a .hwx held in the node
 * (embed_mode 1, its bytes in ep_cache_context) or a file beneath the model's directory
 * (embed_mode 0, ep_cache_context its path; for a model from memory, beneath the directory of the
 * session's ep.context_file_path). The node's inputs and outputs are the program's, in the order
 * of their buffer index, or as the INTS attributes ane_src_index and ane_dst_index give. Their
 * shapes give each buffer's rows (README.md, "The engine's buffers"); float32 and float16 tensors
 * are taken and given, and the engine computes in float16.
 *
 * Session options: ep.AneExecutionProvider.device (the node, else libane's choice) and
 * ep.AneExecutionProvider.timeout_ms (a run's, 3000 by default).
 */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/openat2.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "onnxruntime_c_api.h"
#include "../ane_internal.h"

/* the API asked for, 1.24's, whatever the headers' (newer ONNX Runtimes run it too) */
#define ANE_ORT_API 24
#if ORT_API_VERSION < ANE_ORT_API
#error "ONNX Runtime's headers are older than 1.24"
#endif

#define EP_NAME	  "AneExecutionProvider"
#define EP_VENDOR "libane"
/* Apple's PCI vendor ID: ONNX Runtime's policies pair a factory with devices of its vendor */
#define EP_VENDOR_ID   0x106B
#define OPT_DEVICE     "ep." EP_NAME ".device"
#define OPT_TIMEOUT    "ep." EP_NAME ".timeout_ms"
#define OPT_CTX_FILE   "ep.context_file_path"
#define OPT_CTX_ENABLE "ep.context_enable"
#define MAX_DIMS       8
#define EXPORT	       __attribute__((visibility("default")))

#define RETURN_IF_ERROR(expr)                                                                      \
	do {                                                                                       \
		OrtStatus *st_ = (expr);                                                           \
		if (st_)                                                                           \
			return st_;                                                                \
	} while (0)

static const OrtApi *api;
static const OrtEpApi *ep_api;

struct factory {
	OrtEpFactory base;
	OrtHardwareDevice *hw; /* made at the first query, kept until the factory goes */
};

struct ep {
	OrtEp base;
	struct ane *dev;
	char *ctx_dir;	 /* ep.context_file_path's directory, or NULL */
	int timeout_ms;	 /* 0: libane's */
	bool ctx_enable; /* a context model asked for, which a compiled one cannot give */
	pthread_mutex_t lock;
	struct kernel *kernels; /* every compiled node, freed with the EP at the latest */
};

/* one of the node's inputs or outputs */
#define ANE_PAGE 16384 /* a program's buffers are whole ones */

struct io {
	char *name;
	int buf;      /* libane's input or output number */
	ssize_t slot; /* the fused node's input or output; -1: an output it drops */
	void *map;
	ONNXTensorElementDataType type; /* float or float16 */
	int64_t dims[MAX_DIMS];
	size_t ndims;
	size_t rows, width, stride; /* the buffer: rows of width halves, stride bytes apart */
};

struct values {
	struct io *io;
	size_t n;
};

struct kernel {
	OrtNodeComputeInfo base;
	struct ep *ep;
	struct kernel *next;
	char *name;
	struct ane_nn *nn;
	struct values in, out;
	pthread_mutex_t lock; /* a program's buffers serve one run at a time */
};

static OrtStatus *fail(OrtErrorCode code, const char *fmt, ...)
	__attribute__((format(printf, 2, 3)));

static OrtStatus *fail(OrtErrorCode code, const char *fmt, ...)
{
	char msg[512];
	va_list ap;
	int n;

	n = snprintf(msg, sizeof(msg), "ane: ");
	va_start(ap, fmt);
	vsnprintf(msg + n, sizeof(msg) - (size_t)n, fmt, ap);
	va_end(ap);
	return api->CreateStatus(code, msg);
}

static OrtStatus *no_memory(void)
{
	return fail(ORT_FAIL, "out of memory");
}

/* a negative errno from libane or the system */
static OrtStatus *errno_fail(int err, const char *what)
{
	return fail(err == -EINVAL ? ORT_INVALID_ARGUMENT : ORT_EP_FAIL, "%s: %s", what,
		    strerror(-err));
}

/* the directory of PATH */
static char *dir_of(const char *path)
{
	const char *slash = strrchr(path, '/');

	if (!slash)
		return strdup(".");
	return slash == path ? strdup("/") : strndup(path, (size_t)(slash - path));
}

/* ---- the node's attributes ---- */

/* NODE's attribute NAME, or NULL where it has none */
static const OrtOpAttr *attr_get(const OrtNode *node, const char *name)
{
	const OrtOpAttr *a = NULL;
	OrtStatus *st;

	st = api->Node_GetAttributeByName(node, name, &a);
	if (st) {
		api->ReleaseStatus(st);
		return NULL;
	}
	return a;
}

/* the bytes of A, a STRING or INTS attribute, NUL-terminated (*LEN leaves the NUL out) */
static OrtStatus *attr_bytes(const OrtOpAttr *a, OrtOpAttrType type, void **out, size_t *len)
{
	OrtStatus *st;
	size_t n = 0;
	char *buf;

	/* a probe with no room fails and gives the size */
	st = api->ReadOpAttr(a, type, NULL, 0, &n);
	if (st)
		api->ReleaseStatus(st);
	buf = malloc(n + 1);
	if (!buf)
		return no_memory();
	if (n) {
		st = api->ReadOpAttr(a, type, buf, n, &n);
		if (st) {
			free(buf);
			return st;
		}
	}
	buf[n] = 0;
	*out = buf;
	*len = n;
	return NULL;
}

/* a STRING attribute, which may hold binary data; NULL and 0 where it is absent */
static OrtStatus *attr_string(const OrtNode *node, const char *name, char **out, size_t *len)
{
	const OrtOpAttr *a = attr_get(node, name);
	void *buf = NULL;

	*out = NULL;
	*len = 0;
	if (!a)
		return NULL;
	RETURN_IF_ERROR(attr_bytes(a, ORT_OP_ATTR_STRING, &buf, len));
	*out = buf;
	return NULL;
}

/* an INTS attribute; *COUNT -1 where it is absent */
static OrtStatus *attr_ints(const OrtNode *node, const char *name, int64_t **out, ssize_t *count)
{
	const OrtOpAttr *a = attr_get(node, name);
	void *buf = NULL;
	size_t len = 0;

	*out = NULL;
	*count = -1;
	if (!a)
		return NULL;
	RETURN_IF_ERROR(attr_bytes(a, ORT_OP_ATTR_INTS, &buf, &len));
	*out = buf;
	*count = (ssize_t)(len / sizeof(**out));
	return NULL;
}

static OrtStatus *attr_int(const OrtNode *node, const char *name, int64_t def, int64_t *out)
{
	const OrtOpAttr *a = attr_get(node, name);
	size_t len;

	*out = def;
	return a ? api->ReadOpAttr(a, ORT_OP_ATTR_INT, out, sizeof(*out), &len) : NULL;
}

/* ---- the graph ---- */

/* whether NODE is an EPContext node of ours */
static OrtStatus *is_ours(const OrtNode *node, bool *ours)
{
	const char *op, *domain;
	int64_t main_context;
	char *source;
	size_t len;

	*ours = false;
	RETURN_IF_ERROR(api->Node_GetOperatorType(node, &op));
	RETURN_IF_ERROR(api->Node_GetDomain(node, &domain));
	if (strcmp(op, "EPContext") != 0 || strcmp(domain, "com.microsoft") != 0)
		return NULL;
	RETURN_IF_ERROR(attr_int(node, "main_context", 1, &main_context));
	RETURN_IF_ERROR(attr_string(node, "source", &source, &len));
	if (main_context == 1 && source && strcmp(source, "ane") == 0)
		*ours = true;
	free(source);
	return NULL;
}

/* NODE's inputs or outputs (OUT); an omitted optional one is NULL */
static OrtStatus *node_values(const OrtNode *node, bool out, const OrtValueInfo ***vi, size_t *n)
{
	OrtStatus *st;

	*vi = NULL;
	RETURN_IF_ERROR(out ? api->Node_GetNumOutputs(node, n) : api->Node_GetNumInputs(node, n));
	*vi = (const OrtValueInfo **)calloc(*n ? *n : 1, sizeof(**vi));
	if (!*vi)
		return no_memory();
	st = out ? api->Node_GetOutputs(node, *vi, *n) : api->Node_GetInputs(node, *vi, *n);
	if (st) {
		free((void *)*vi);
		*vi = NULL;
	}
	return st;
}

static OrtStatus *ep_capability(OrtEp *base, const OrtGraph *graph, OrtEpGraphSupportInfo *info)
{
	OrtNodeFusionOptions opts = { .ort_version_supported = ANE_ORT_API };
	const OrtNode **nodes;
	OrtStatus *st;
	bool ours;
	size_t n;

	RETURN_IF_ERROR(api->Graph_GetNumNodes(graph, &n));
	if (!n)
		return NULL;
	nodes = (const OrtNode **)calloc(n, sizeof(*nodes));
	if (!nodes)
		return no_memory();
	st = api->Graph_GetNodes(graph, nodes, n);
	/* each node a program: a fused node of its own */
	for (size_t i = 0; !st && i < n; i++) {
		st = is_ours(nodes[i], &ours);
		if (!st && ours)
			st = ep_api->EpGraphSupportInfo_AddNodesToFuse(info, &nodes[i], 1, &opts);
	}
	free((void *)nodes);
	return st;
}

/* ---- the program ---- */

/* REL, ep_cache_context, as a path beneath the model's directory: relative, with no ".." */
static OrtStatus *check_relative(const char *rel)
{
	if (!*rel || *rel == '/')
		return fail(ORT_INVALID_GRAPH, "ep_cache_context '%s' is not a relative path", rel);
	for (const char *p = rel;; p++) {
		size_t n = strcspn(p, "/");

		if (n == 2 && p[0] == '.' && p[1] == '.')
			return fail(ORT_INVALID_GRAPH,
				    "ep_cache_context '%s' leaves the model's directory", rel);
		p += n;
		if (!*p)
			return NULL;
	}
}

/* the program REL beneath the directory DFD: no ".." or symlink out of it, a regular file */
static OrtStatus *load_file(struct ane *dev, int dfd, const char *rel, struct ane_nn **nn)
{
	struct open_how how = {
		.flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC,
		.resolve = RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS,
	};
	int fd, r;

	RETURN_IF_ERROR(check_relative(rel));
	fd = (int)syscall(SYS_openat2, dfd, rel, &how, sizeof(how));
	if (fd < 0 && errno == EXDEV)
		return fail(ORT_INVALID_GRAPH, "ep_cache_context '%s' leaves the model's directory",
			    rel);
	if (fd < 0)
		return errno_fail(-errno, rel);
	r = ane_load_fd(dev, fd, nn);
	close(fd);
	if (r == -EINVAL)
		return fail(ORT_INVALID_GRAPH, "%s is not a program file", rel);
	return r ? errno_fail(r, rel) : NULL;
}

/* the directory program files are beneath, opened: the model's, else ep.context_file_path's */
static OrtStatus *open_program_dir(struct ep *ep, const OrtGraph *graph, int *dfd)
{
	const ORTCHAR_T *model = NULL;
	OrtStatus *st;
	char *dir;

	*dfd = -1;
	st = api->Graph_GetModelPath(graph, &model);
	if (st) {
		api->ReleaseStatus(st);
		model = NULL;
	}
	if (model && *model)
		dir = dir_of(model);
	else if (ep->ctx_dir)
		dir = strdup(ep->ctx_dir);
	else
		return fail(ORT_INVALID_ARGUMENT,
			    "a model from memory names its program by path: set " OPT_CTX_FILE);
	if (!dir)
		return no_memory();
	*dfd = open(dir, O_PATH | O_DIRECTORY | O_CLOEXEC);
	st = *dfd < 0 ? errno_fail(-errno, dir) : NULL;
	free(dir);
	return st;
}

static OrtStatus *load_program(struct ep *ep, const OrtGraph *graph, const OrtNode *node,
			       struct ane_nn **nn)
{
	OrtStatus *st;
	int64_t embed;
	int dfd, r;
	size_t len;
	char *ctx;

	RETURN_IF_ERROR(attr_int(node, "embed_mode", 1, &embed));
	RETURN_IF_ERROR(attr_string(node, "ep_cache_context", &ctx, &len));
	if (!len) {
		st = fail(ORT_INVALID_GRAPH, "an EPContext node without ep_cache_context");
	} else if (embed) {
		r = ane_load_mem(ep->dev, ctx, len, nn);
		st = r ? errno_fail(r, "the node's program") : NULL;
	} else {
		st = open_program_dir(ep, graph, &dfd);
		if (!st)
			st = load_file(ep->dev, dfd, ctx, nn);
		if (dfd >= 0)
			close(dfd);
	}
	free(ctx);
	if (!st && ane_procs(*nn) != 1)
		st = fail(ORT_INVALID_GRAPH, "a program of %d procedures", ane_procs(*nn));
	return st;
}

/* ---- the node's values and the program's buffers ---- */

static int buf_count(struct ane_nn *nn, bool out)
{
	return out ? ane_dst_count(nn, 0) : ane_src_count(nn, 0);
}

static int buf_index(struct ane_nn *nn, bool out, int i)
{
	return out ? ane_dst_index(nn, 0, i) : ane_src_index(nn, 0, i);
}

/* the buffer the node's J-th value takes: the one at program index *INDEX, else the J-th */
static OrtStatus *find_buf(struct ane_nn *nn, bool out, const int64_t *index, size_t j,
			   struct io *io)
{
	int n = buf_count(nn, out);

	if (!index) {
		io->buf = (int)j;
		return NULL;
	}
	for (io->buf = 0; io->buf < n; io->buf++)
		if (buf_index(nn, out, io->buf) == *index)
			return NULL;
	return fail(ORT_INVALID_GRAPH, "%s: the program has no buffer at index %lld", io->name,
		    (long long)*index);
}

/*
 * The buffer's SIZE bytes as one row of the last axis' halves for each index of the others. A row
 * is a multiple of 64 bytes, and the driver's size the rows' rounded up to a 16 KiB page.
 */
static OrtStatus *io_layout(struct io *io, size_t size)
{
	size_t used;

	io->rows = 1;
	for (size_t d = 0; d < io->ndims; d++) {
		if (io->dims[d] < 1)
			return fail(ORT_INVALID_GRAPH, "%s: axis %zu is not fixed", io->name, d);
		if (d + 1 < io->ndims &&
		    __builtin_mul_overflow(io->rows, (size_t)io->dims[d], &io->rows))
			return fail(ORT_INVALID_GRAPH, "%s: too many rows", io->name);
	}
	io->width = (size_t)io->dims[io->ndims - 1];
	if (io->width > (SIZE_MAX - 63) / 2)
		return fail(ORT_INVALID_GRAPH, "%s: the last axis is too long", io->name);
	io->stride = (2 * io->width + 63) & ~(size_t)63;
	if (__builtin_mul_overflow(io->rows, io->stride, &used) || used > size ||
	    size - used >= ANE_PAGE)
		return fail(ORT_INVALID_GRAPH,
			    "%s: a %zu-byte buffer is not %zu rows of %zu halves", io->name, size,
			    io->rows, io->width);
	return NULL;
}

/* IO's type and shape from VI, and the layout of its buffer */
static OrtStatus *io_tensor(struct io *io, const OrtValueInfo *vi, struct ane_nn *nn, bool out)
{
	const OrtTensorTypeAndShapeInfo *tsi;
	const OrtTypeInfo *ti;
	ssize_t size;

	RETURN_IF_ERROR(api->GetValueInfoTypeInfo(vi, &ti));
	RETURN_IF_ERROR(api->CastTypeInfoToTensorInfo(ti, &tsi));
	if (!tsi)
		return fail(ORT_INVALID_GRAPH, "%s is not a tensor", io->name);
	RETURN_IF_ERROR(api->GetTensorElementType(tsi, &io->type));
	if (io->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
	    io->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
		return fail(ORT_INVALID_GRAPH, "%s: float or float16 only", io->name);
	RETURN_IF_ERROR(api->GetDimensionsCount(tsi, &io->ndims));
	if (io->ndims < 1 || io->ndims > MAX_DIMS)
		return fail(ORT_INVALID_GRAPH, "%s: %zu axes", io->name, io->ndims);
	RETURN_IF_ERROR(api->GetDimensions(tsi, io->dims, io->ndims));
	size = out ? ane_dst_size(nn, 0, io->buf) : ane_src_size(nn, 0, io->buf);
	if (size < 0)
		return errno_fail((int)size, io->name);
	io->map = out ? (void *)ane_dst_ptr(nn, 0, io->buf) : ane_src_ptr(nn, 0, io->buf);
	return io_layout(io, (size_t)size);
}

/* the node's J-th value VI in IOS[J], bound to a buffer no earlier one has */
static OrtStatus *bind_one(struct ane_nn *nn, bool out, const OrtValueInfo *vi, size_t j,
			   const int64_t *index, struct io *ios)
{
	const char *kind = out ? "output" : "input";
	struct io *io = &ios[j];
	const char *name;

	if (!vi)
		return fail(ORT_INVALID_GRAPH, "the node omits its %s %zu", kind, j);
	RETURN_IF_ERROR(api->GetValueInfoName(vi, &name));
	io->name = strdup(name);
	if (!io->name)
		return no_memory();
	RETURN_IF_ERROR(find_buf(nn, out, index, j, io));
	for (size_t m = 0; m < j; m++)
		if (ios[m].buf == io->buf)
			return fail(ORT_INVALID_GRAPH, "%s: its buffer is another %s's too", name,
				    kind);
	return io_tensor(io, vi, nn, out);
}

/*
 * Pair the node's values with the fused node's, by name: ONNX Runtime may order them otherwise,
 * gives the fused node a tensor fed to two inputs once, and drops unused outputs
 */
static OrtStatus *pair_fused(struct values *v, const OrtNode *fused, bool out)
{
	const char *kind = out ? "output" : "input";
	const OrtValueInfo **vi;
	OrtStatus *st;
	size_t n, j, m;

	RETURN_IF_ERROR(node_values(fused, out, &vi, &n));
	for (m = 0; m < v->n; m++)
		v->io[m].slot = -1;
	for (j = 0, st = NULL; !st && j < n; j++) {
		const char *name;
		bool found = false;

		if (!vi[j]) {
			st = fail(ORT_EP_FAIL, "the fused node omits an %s", kind);
			break;
		}
		st = api->GetValueInfoName(vi[j], &name);
		for (m = 0; !st && m < v->n; m++) {
			if (strcmp(v->io[m].name, name) == 0) {
				v->io[m].slot = (ssize_t)j;
				found = true;
			}
		}
		if (!st && !found)
			st = fail(ORT_EP_FAIL, "the fused node's %s %s is not the node's", kind,
				  name);
	}
	for (m = 0; !st && !out && m < v->n; m++)
		if (v->io[m].slot < 0)
			st = fail(ORT_EP_FAIL, "the fused node has no input %s", v->io[m].name);
	free((void *)vi);
	return st;
}

/* the node's inputs or outputs (OUT): bound to the program's buffers, paired with FUSED's */
static OrtStatus *bind_values(struct kernel *k, const OrtNode *node, const OrtNode *fused, bool out)
{
	const char *kind = out ? "outputs" : "inputs";
	struct values *v = out ? &k->out : &k->in;
	const OrtValueInfo **vi = NULL;
	int64_t *index;
	ssize_t nindex;
	OrtStatus *st;
	size_t n;
	int count;

	RETURN_IF_ERROR(attr_ints(node, out ? "ane_dst_index" : "ane_src_index", &index, &nindex));
	st = node_values(node, out, &vi, &n);
	if (st)
		goto out;
	count = buf_count(k->nn, out);
	if (count < 0)
		st = errno_fail(count, "the program's buffers");
	else if ((size_t)count != n)
		st = fail(ORT_INVALID_GRAPH, "the program has %d %s, the node %zu", count, kind, n);
	else if (nindex >= 0 && (size_t)nindex != n)
		st = fail(ORT_INVALID_GRAPH, "%zd indices for %zu %s", nindex, n, kind);
	if (st)
		goto out;
	v->io = calloc(n ? n : 1, sizeof(*v->io));
	if (!v->io) {
		st = no_memory();
		goto out;
	}
	v->n = n;
	for (size_t j = 0; !st && j < n; j++)
		st = bind_one(k->nn, out, vi[j], j, nindex >= 0 ? &index[j] : NULL, v->io);
	if (!st)
		st = pair_fused(v, fused, out);
out:
	free((void *)vi);
	free(index);
	return st;
}

/* ---- running ---- */

static size_t elem_size(ONNXTensorElementDataType type)
{
	return type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? sizeof(float) : sizeof(_Float16);
}

/*
 * float32 to float16 and back, 16 at a time: -O2 vectorizes no loop of a length known only at run
 * time, and the engine's buffers are read and written in whole registers
 */
static void to_half(float16_t *out, const float *in, size_t n)
{
	size_t c = 0;

	for (; c + 16 <= n; c += 16) {
		const float32x4x4_t v = vld1q_f32_x4(in + c);
		const float16x8x2_t h = { { vcvt_high_f16_f32(vcvt_f16_f32(v.val[0]), v.val[1]),
					    vcvt_high_f16_f32(vcvt_f16_f32(v.val[2]), v.val[3]) } };

		vst1q_f16_x2(out + c, h);
	}
	for (; c < n; c++)
		out[c] = (float16_t)in[c];
}

static void to_float(float *out, const float16_t *in, size_t n)
{
	size_t c = 0;

	for (; c + 16 <= n; c += 16) {
		const float16x8x2_t h = vld1q_f16_x2(in + c);
		const float32x4x4_t v = {
			{ vcvt_f32_f16(vget_low_f16(h.val[0])), vcvt_high_f32_f16(h.val[0]),
			  vcvt_f32_f16(vget_low_f16(h.val[1])), vcvt_high_f32_f16(h.val[1]) }
		};

		vst1q_f32_x4(out + c, v);
	}
	for (; c < n; c++)
		out[c] = (float)in[c];
}

/* the fused node's input into IO's buffer, a row at a time */
static OrtStatus *send_input(OrtKernelContext *ctx, const struct io *io)
{
	OrtTensorTypeAndShapeInfo *tsi;
	ONNXTensorElementDataType type;
	const OrtValue *v;
	const void *src;
	OrtStatus *st;
	size_t elems;

	RETURN_IF_ERROR(api->KernelContext_GetInput(ctx, (size_t)io->slot, &v));
	RETURN_IF_ERROR(api->GetTensorTypeAndShape(v, &tsi));
	st = api->GetTensorElementType(tsi, &type);
	if (!st)
		st = api->GetTensorShapeElementCount(tsi, &elems);
	api->ReleaseTensorTypeAndShapeInfo(tsi);
	if (st)
		return st;
	if (type != io->type || elems != io->rows * io->width)
		return fail(ORT_INVALID_ARGUMENT, "%s: not the node's type or size", io->name);
	RETURN_IF_ERROR(api->GetTensorData(v, &src));
	for (size_t r = 0; r < io->rows; r++) {
		_Float16 *row = (_Float16 *)((char *)io->map + (r * io->stride));
		const char *in = (const char *)src + (r * io->width * elem_size(type));

		if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
			memcpy(row, in, io->width * sizeof(*row));
			continue;
		}
		to_half((float16_t *)row, (const float *)in, io->width);
	}
	return NULL;
}

/* the fused node's output from IO's buffer, a row at a time */
static OrtStatus *take_output(OrtKernelContext *ctx, const struct io *io)
{
	OrtValue *v;
	void *dst;

	RETURN_IF_ERROR(
		api->KernelContext_GetOutput(ctx, (size_t)io->slot, io->dims, io->ndims, &v));
	RETURN_IF_ERROR(api->GetTensorMutableData(v, &dst));
	for (size_t r = 0; r < io->rows; r++) {
		const _Float16 *row = (const _Float16 *)((const char *)io->map + (r * io->stride));
		char *out = (char *)dst + (r * io->width * elem_size(io->type));

		if (io->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
			memcpy(out, row, io->width * sizeof(*row));
			continue;
		}
		to_float((float *)out, (const float16_t *)row, io->width);
	}
	return NULL;
}

static OrtStatus *kernel_run(struct kernel *k, OrtKernelContext *ctx)
{
	int r;

	for (size_t j = 0; j < k->in.n; j++)
		RETURN_IF_ERROR(send_input(ctx, &k->in.io[j]));
	r = ane_run(k->nn, 0, k->ep->timeout_ms);
	if (r)
		return errno_fail(r, k->name);
	for (size_t j = 0; j < k->out.n; j++)
		if (k->out.io[j].slot >= 0)
			RETURN_IF_ERROR(take_output(ctx, &k->out.io[j]));
	return NULL;
}

static OrtStatus *kernel_compute(OrtNodeComputeInfo *base, void *state, OrtKernelContext *ctx)
{
	struct kernel *k = (struct kernel *)base;
	OrtStatus *st;

	pthread_mutex_lock(&k->lock);
	st = kernel_run(k, ctx);
	pthread_mutex_unlock(&k->lock);
	return st;
}

/* a kernel is its node's state */
static OrtStatus *kernel_state(OrtNodeComputeInfo *base, OrtNodeComputeContext *ctx, void **state)
{
	*state = base;
	return NULL;
}

static void kernel_release_state(OrtNodeComputeInfo *base, void *state)
{
}

/* ---- compiling ---- */

static void values_free(struct values *v)
{
	for (size_t j = 0; v->io && j < v->n; j++)
		free(v->io[j].name);
	free(v->io);
}

static void kernel_free(struct kernel *k)
{
	ane_free(k->nn);
	values_free(&k->in);
	values_free(&k->out);
	free(k->name);
	pthread_mutex_destroy(&k->lock);
	free(k);
}

static struct kernel *kernel_new(struct ep *ep, const char *name)
{
	struct kernel *k = calloc(1, sizeof(*k));

	if (!k)
		return NULL;
	k->name = strdup(name);
	if (!k->name) {
		free(k);
		return NULL;
	}
	pthread_mutex_init(&k->lock, NULL);
	k->ep = ep;
	k->base.ort_version_supported = ANE_ORT_API;
	k->base.CreateState = kernel_state;
	k->base.Compute = kernel_compute;
	k->base.ReleaseState = kernel_release_state;
	return k;
}

/* GRAPH's node: one, an EPContext node of ours */
static OrtStatus *graph_node(const OrtGraph *graph, const OrtNode **node)
{
	bool ours;
	size_t n;

	*node = NULL;
	RETURN_IF_ERROR(api->Graph_GetNumNodes(graph, &n));
	if (n != 1)
		return fail(ORT_EP_FAIL, "a fused graph of %zu nodes", n);
	RETURN_IF_ERROR(api->Graph_GetNodes(graph, node, 1));
	RETURN_IF_ERROR(is_ours(*node, &ours));
	return ours ? NULL : fail(ORT_EP_FAIL, "asked to compile a node that is not ours");
}

/* the kernel of the fused node FUSED, whose graph is GRAPH, on the EP's list */
static OrtStatus *compile_one(struct ep *ep, const OrtGraph *graph, const OrtNode *fused,
			      OrtNodeComputeInfo **info)
{
	const OrtNode *node;
	struct kernel *k;
	const char *name;
	OrtStatus *st;

	RETURN_IF_ERROR(graph_node(graph, &node));
	RETURN_IF_ERROR(api->Node_GetName(fused, &name));
	k = kernel_new(ep, name);
	if (!k)
		return no_memory();
	st = load_program(ep, graph, node, &k->nn);
	if (!st)
		st = bind_values(k, node, fused, false);
	if (!st)
		st = bind_values(k, node, fused, true);
	if (st) {
		kernel_free(k);
		return st;
	}
	pthread_mutex_lock(&ep->lock);
	k->next = ep->kernels;
	ep->kernels = k;
	pthread_mutex_unlock(&ep->lock);
	*info = &k->base;
	return NULL;
}

static OrtStatus *ep_compile(OrtEp *base, const OrtGraph **graphs, const OrtNode **fused,
			     size_t count, OrtNodeComputeInfo **infos, OrtNode **ctx_nodes)
{
	struct ep *ep = (struct ep *)base;

	for (size_t i = 0; i < count; i++) {
		infos[i] = NULL;
		ctx_nodes[i] = NULL;
	}
	if (ep->ctx_enable && count)
		return fail(ORT_INVALID_ARGUMENT,
			    "the model's ane nodes are compiled already: " OPT_CTX_ENABLE
			    " has no context to write");
	for (size_t i = 0; i < count; i++)
		RETURN_IF_ERROR(compile_one(ep, graphs[i], fused[i], &infos[i]));
	return NULL;
}

static void ep_release_infos(OrtEp *base, OrtNodeComputeInfo **infos, size_t n)
{
	struct ep *ep = (struct ep *)base;

	pthread_mutex_lock(&ep->lock);
	for (size_t i = 0; i < n; i++) {
		for (struct kernel **p = &ep->kernels; *p; p = &(*p)->next) {
			struct kernel *k = *p;

			if (&k->base == infos[i]) {
				*p = k->next;
				kernel_free(k);
				break;
			}
		}
	}
	pthread_mutex_unlock(&ep->lock);
}

/* ---- the EP ---- */

static const char *ep_name(const OrtEp *base)
{
	return EP_NAME;
}

/* each program locks its own buffers */
static OrtStatus *ep_concurrent(OrtEp *base, bool *yes)
{
	*yes = true;
	return NULL;
}

/* session option KEY's value, or NULL where it is unset */
static OrtStatus *option(const OrtSessionOptions *so, const char *key, char **out)
{
	OrtStatus *st;
	size_t n = 0;
	int has = 0;

	*out = NULL;
	RETURN_IF_ERROR(api->HasSessionConfigEntry(so, key, &has));
	if (!has)
		return NULL;
	RETURN_IF_ERROR(api->GetSessionConfigEntry(so, key, NULL, &n));
	*out = malloc(n);
	if (!*out)
		return no_memory();
	st = api->GetSessionConfigEntry(so, key, *out, &n);
	if (st) {
		free(*out);
		*out = NULL;
	}
	return st;
}

static OrtStatus *parse_timeout(const char *s, int *ms)
{
	char *end;
	long v;

	errno = 0;
	v = strtol(s, &end, 10);
	if (!*s || *end || errno || v < 1 || v > INT_MAX)
		return fail(ORT_INVALID_ARGUMENT, OPT_TIMEOUT " '%s' is not a count of ms", s);
	*ms = (int)v;
	return NULL;
}

static OrtStatus *ep_configure(struct ep *ep, const OrtSessionOptions *so)
{
	OrtStatus *st = NULL;
	char *v;
	int r;

	RETURN_IF_ERROR(option(so, OPT_TIMEOUT, &v));
	if (v)
		st = parse_timeout(v, &ep->timeout_ms);
	free(v);
	if (st)
		return st;
	RETURN_IF_ERROR(option(so, OPT_CTX_FILE, &v));
	if (v) {
		ep->ctx_dir = dir_of(v);
		free(v);
		if (!ep->ctx_dir)
			return no_memory();
	}
	RETURN_IF_ERROR(option(so, OPT_CTX_ENABLE, &v));
	if (v && strcmp(v, "1") == 0)
		ep->ctx_enable = true;
	free(v);
	RETURN_IF_ERROR(option(so, OPT_DEVICE, &v));
	r = ane_open(&ep->dev, v && *v ? v : NULL);
	free(v);
	return r ? errno_fail(r, "the device") : NULL;
}

static void ep_free(struct ep *ep)
{
	while (ep->kernels) {
		struct kernel *k = ep->kernels;

		ep->kernels = k->next;
		kernel_free(k);
	}
	ane_close(ep->dev);
	free(ep->ctx_dir);
	pthread_mutex_destroy(&ep->lock);
	free(ep);
}

/* ---- the factory ---- */

static const char *factory_name(const OrtEpFactory *f)
{
	return EP_NAME;
}

static const char *factory_vendor(const OrtEpFactory *f)
{
	return EP_VENDOR;
}

static uint32_t factory_vendor_id(const OrtEpFactory *f)
{
	return EP_VENDOR_ID;
}

static const char *factory_version(const OrtEpFactory *f)
{
	return ANE_VERSION;
}

/* a device of our own where libane opens one; none, and no error, elsewhere */
static OrtStatus *factory_devices(OrtEpFactory *base, const OrtHardwareDevice *const *devices,
				  size_t num_devices, OrtEpDevice **ep_devices, size_t max,
				  size_t *num)
{
	struct factory *f = (struct factory *)base;
	struct ane *dev;

	*num = 0;
	if (max < 1 || ane_open(&dev, NULL))
		return NULL;
	ane_close(dev);
	if (!f->hw)
		RETURN_IF_ERROR(ep_api->CreateHardwareDevice(
			OrtHardwareDeviceType_NPU, EP_VENDOR_ID, 0, "Apple", NULL, &f->hw));
	RETURN_IF_ERROR(ep_api->CreateEpDevice(base, f->hw, NULL, NULL, &ep_devices[0]));
	*num = 1;
	return NULL;
}

static OrtStatus *factory_create_ep(OrtEpFactory *f, const OrtHardwareDevice *const *devices,
				    const OrtKeyValuePairs *const *meta, size_t n,
				    const OrtSessionOptions *so, const OrtLogger *logger,
				    OrtEp **out)
{
	struct ep *ep;
	OrtStatus *st;

	*out = NULL;
	ep = calloc(1, sizeof(*ep));
	if (!ep)
		return no_memory();
	pthread_mutex_init(&ep->lock, NULL);
	ep->base.ort_version_supported = ANE_ORT_API;
	ep->base.GetName = ep_name;
	ep->base.GetCapability = ep_capability;
	ep->base.Compile = ep_compile;
	ep->base.ReleaseNodeComputeInfos = ep_release_infos;
	ep->base.IsConcurrentRunSupported = ep_concurrent;
	st = ep_configure(ep, so);
	if (st) {
		ep_free(ep);
		return st;
	}
	*out = &ep->base;
	return NULL;
}

static void factory_release_ep(OrtEpFactory *f, OrtEp *base)
{
	if (base)
		ep_free((struct ep *)base);
}

/* CPU memory only: no allocator, data transfer or stream */
static OrtStatus *factory_allocator(OrtEpFactory *f, const OrtMemoryInfo *info,
				    const OrtKeyValuePairs *opts, OrtAllocator **out)
{
	*out = NULL;
	return NULL;
}

static void factory_release_allocator(OrtEpFactory *f, OrtAllocator *a)
{
}

static OrtStatus *factory_transfer(OrtEpFactory *f, OrtDataTransferImpl **out)
{
	*out = NULL;
	return NULL;
}

static bool factory_stream_aware(const OrtEpFactory *f)
{
	return false;
}

static OrtStatus *factory_stream(OrtEpFactory *f, const OrtMemoryDevice *md,
				 const OrtKeyValuePairs *opts, OrtSyncStreamImpl **out)
{
	*out = NULL;
	return NULL;
}

/* ---- the library's entry points ---- */

// NOLINTNEXTLINE(misc-use-internal-linkage): ONNX Runtime's entry point
EXPORT OrtStatus *CreateEpFactories(const char *registered_name, const OrtApiBase *base,
				    const OrtLogger *logger, OrtEpFactory **factories, size_t max,
				    size_t *num)
{
	struct factory *f;

	*num = 0;
	api = base->GetApi(ANE_ORT_API);
	if (!api)
		return NULL; /* older than 1.24: nothing to offer */
	ep_api = api->GetEpApi();
	if (max < 1)
		return fail(ORT_INVALID_ARGUMENT, "no room for a factory");
	f = calloc(1, sizeof(*f));
	if (!f)
		return no_memory();
	f->base.ort_version_supported = ANE_ORT_API;
	f->base.GetName = factory_name;
	f->base.GetVendor = factory_vendor;
	f->base.GetVendorId = factory_vendor_id;
	f->base.GetVersion = factory_version;
	f->base.GetSupportedDevices = factory_devices;
	f->base.CreateEp = factory_create_ep;
	f->base.ReleaseEp = factory_release_ep;
	f->base.CreateAllocator = factory_allocator;
	f->base.ReleaseAllocator = factory_release_allocator;
	f->base.CreateDataTransfer = factory_transfer;
	f->base.IsStreamAware = factory_stream_aware;
	f->base.CreateSyncStreamForDevice = factory_stream;
	factories[0] = &f->base;
	*num = 1;
	return NULL;
}

// NOLINTNEXTLINE(misc-use-internal-linkage): ONNX Runtime's entry point
EXPORT OrtStatus *ReleaseEpFactory(OrtEpFactory *base)
{
	struct factory *f = (struct factory *)base;

	if (f && f->hw)
		ep_api->ReleaseHardwareDevice(f->hw);
	free(f);
	return NULL;
}
