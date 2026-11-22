// SPDX-License-Identifier: LGPL-2.1-or-later
/* libane (ane.h) over apple-ane's uAPI (apple_ane_accel.h) and DRM syncobjs */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <drm/drm.h>
#include <linux/sync_file.h>
#include "apple_ane_accel.h"
#include "ane_internal.h"

#define DRIVER_NAME	   "apple-ane"
#define ACCEL_DIR	   "/dev/accel"
#define DEFAULT_TIMEOUT_MS 3000

struct ane {
	int fd;
	size_t page;
};

struct bo {
	uint32_t handle;
	size_t size; /* whole pages */
	void *map;
};

/* a procedure's buffers, made at its first use */
struct proc {
	bool ready;
	bool busy; /* a run timed out: sync holds its fence, and it may still use the buffers */
	uint32_t sync;
	unsigned int nbufs;
	struct drm_apple_ane_buf_info *info;
	struct drm_apple_ane_submit_buf *bind;
	struct bo *bo;
	/* positions in info: the nsrc inputs, the ndst outputs, the rest; each by index */
	unsigned int *order;
	unsigned int nsrc, ndst;
};

struct ane_nn {
	struct ane *dev;
	uint32_t program;
	uint32_t nproc;
	struct proc *proc;
};

/* errno, negated; never 0, so that a failure never reads as success */
static int neg_errno(void)
{
	return errno > 0 ? -errno : -EIO;
}

/* an ioctl, restarted as libdrm's drmIoctl() does */
static int xioctl(int fd, unsigned long req, void *arg)
{
	int r;

	do
		r = ioctl(fd, req, arg);
	while (r && (errno == EINTR || errno == EAGAIN));
	return r ? neg_errno() : 0;
}

static void gem_close(struct ane *dev, uint32_t handle)
{
	struct drm_gem_close c = { .handle = handle };

	xioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c);
}

static int bo_create(struct ane *dev, size_t size, struct bo *bo)
{
	struct drm_apple_ane_bo_create c = { 0 };
	void *map;
	int r;

	size = ((size ? size : 1) + dev->page - 1) & ~(dev->page - 1);
	c.size = size;
	r = xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_BO_CREATE, &c);
	if (r)
		return r;
	map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, (off_t)c.offset);
	if (map == MAP_FAILED) {
		r = neg_errno();
		gem_close(dev, c.handle);
		return r;
	}
	*bo = (struct bo){ .handle = c.handle, .size = size, .map = map };
	return 0;
}

static void bo_destroy(struct ane *dev, struct bo *bo)
{
	if (bo->map)
		munmap(bo->map, bo->size);
	if (bo->handle)
		gem_close(dev, bo->handle);
	*bo = (struct bo){ 0 };
}

static bool is_ane(int fd)
{
	char name[sizeof(DRIVER_NAME)] = { 0 };
	struct drm_version v = { .name = name, .name_len = sizeof(name) };

	if (xioctl(fd, DRM_IOCTL_VERSION, &v) || v.name_len != strlen(DRIVER_NAME))
		return false;
	return memcmp(name, DRIVER_NAME, v.name_len) == 0;
}

/* PATH opened if apple-ane drives it: a descriptor, or a negative errno */
static int open_node(const char *path)
{
	int fd = open(path, O_RDWR | O_CLOEXEC);

	if (fd < 0)
		return neg_errno();
	if (!is_ane(fd)) {
		close(fd);
		return -ENODEV;
	}
	return fd;
}

/* accelN */
static int is_accel_node(const struct dirent *e)
{
	size_t k = strlen("accel");
	const char *n = e->d_name + k;

	return !strncmp(e->d_name, "accel", k) && *n && !n[strspn(n, "0123456789")];
}

/* the first apple-ane node of /dev/accel/accelN, by N */
static int open_first(void)
{
	struct dirent **ents;
	int n, fd = -ENODEV;

	n = scandir(ACCEL_DIR, &ents, is_accel_node, versionsort);
	for (int i = 0; i < n && fd < 0; i++) {
		char path[sizeof(ACCEL_DIR "/") + sizeof(ents[i]->d_name)];
		int r;

		snprintf(path, sizeof(path), ACCEL_DIR "/%s", ents[i]->d_name);
		r = open_node(path);
		/* a node that may not be opened says more than -ENODEV */
		if (r >= 0 || fd == -ENODEV)
			fd = r;
	}
	for (int i = 0; i < n; i++)
		free(ents[i]);
	if (n >= 0)
		free((void *)ents);
	return fd;
}

int ane_open(struct ane **out, const char *node)
{
	struct ane *dev;
	int fd;

	*out = NULL;
	if (!node)
		node = getenv("ANE_DEVICE");
	fd = node && *node ? open_node(node) : open_first();
	if (fd < 0)
		return fd;
	dev = malloc(sizeof(*dev));
	if (!dev) {
		close(fd);
		return -ENOMEM;
	}
	dev->fd = fd;
	dev->page = (size_t)sysconf(_SC_PAGESIZE);
	*out = dev;
	return 0;
}

void ane_close(struct ane *dev)
{
	if (!dev)
		return;
	close(dev->fd);
	free(dev);
}

static void program_destroy(struct ane *dev, uint32_t program)
{
	struct drm_apple_ane_program_destroy d = { .program = program };

	xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_PROGRAM_DESTROY, &d);
}

/* the program in HWX's first SIZE bytes */
static int program_create(struct ane *dev, const struct bo *hwx, size_t size, struct ane_nn **out)
{
	struct drm_apple_ane_program_create c = { .handle = hwx->handle, .size = (uint32_t)size };
	struct ane_nn *nn;
	int r;

	r = xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_PROGRAM_CREATE, &c);
	if (r)
		return r;
	nn = calloc(1, sizeof(*nn));
	if (nn)
		nn->proc = calloc(c.procedures ? c.procedures : 1, sizeof(*nn->proc));
	if (!nn || !nn->proc) {
		program_destroy(dev, c.program);
		free(nn);
		return -ENOMEM;
	}
	nn->dev = dev;
	nn->program = c.program;
	nn->nproc = c.procedures;
	*out = nn;
	return 0;
}

/* SIZE bytes of FD from offset 0; -EIO if it is shorter */
static int read_all(int fd, void *buf, size_t size)
{
	size_t done = 0;

	while (done < size) {
		ssize_t n = pread(fd, (char *)buf + done, size - done, (off_t)done);

		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return n ? neg_errno() : -EIO;
		done += (size_t)n;
	}
	return 0;
}

/* a .hwx of SIZE bytes, copied from MEM or else read from FD */
static int load(struct ane *dev, const void *mem, int fd, size_t size, struct ane_nn **out)
{
	struct bo hwx;
	int r;

	*out = NULL;
	if (!size || size > UINT32_MAX)
		return -EINVAL;
	r = bo_create(dev, size, &hwx);
	if (r)
		return r;
	if (mem)
		memcpy(hwx.map, mem, size);
	else
		r = read_all(fd, hwx.map, size);
	if (!r)
		r = program_create(dev, &hwx, size, out);
	/* the driver keeps a copy of its own */
	bo_destroy(dev, &hwx);
	return r;
}

int ane_load_mem(struct ane *dev, const void *hwx, size_t size, struct ane_nn **out)
{
	if (!hwx) {
		*out = NULL;
		return -EINVAL;
	}
	return load(dev, hwx, -1, size, out);
}

int ane_load_fd(struct ane *dev, int fd, struct ane_nn **out)
{
	struct stat st;

	*out = NULL;
	if (fstat(fd, &st))
		return neg_errno();
	if (!S_ISREG(st.st_mode))
		return -EINVAL;
	return load(dev, NULL, fd, (size_t)st.st_size, out);
}

int ane_load(struct ane *dev, const char *path, struct ane_nn **out)
{
	int fd, r;

	*out = NULL;
	/* O_NONBLOCK: a FIFO is refused, not waited on */
	fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0)
		return neg_errno();
	r = ane_load_fd(dev, fd, out);
	close(fd);
	return r;
}

static void proc_release(struct ane *dev, struct proc *p)
{
	if (p->sync) {
		struct drm_syncobj_destroy d = { .handle = p->sync };

		xioctl(dev->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
	}
	/* a run still going holds references of its own to the buffers */
	for (unsigned int i = 0; p->bo && i < p->nbufs; i++)
		bo_destroy(dev, &p->bo[i]);
	free(p->info);
	free(p->bind);
	free(p->bo);
	free(p->order);
	memset(p, 0, sizeof(*p));
}

void ane_free(struct ane_nn *nn)
{
	if (!nn)
		return;
	for (uint32_t i = 0; i < nn->nproc; i++)
		proc_release(nn->dev, &nn->proc[i]);
	program_destroy(nn->dev, nn->program);
	free(nn->proc);
	free(nn);
}

int ane_procs(const struct ane_nn *nn)
{
	return (int)nn->nproc;
}

static unsigned int kind_rank(uint32_t kind)
{
	if (kind == DRM_APPLE_ANE_BUF_INPUT)
		return 0;
	return kind == DRM_APPLE_ANE_BUF_OUTPUT ? 1 : 2;
}

/* inputs, then outputs, then the rest; each by index */
static bool goes_before(const struct drm_apple_ane_buf_info *a,
			const struct drm_apple_ane_buf_info *b)
{
	unsigned int ra = kind_rank(a->kind), rb = kind_rank(b->kind);

	if (ra != rb)
		return ra < rb;
	return a->index < b->index;
}

/* p->order, nsrc and ndst from p->info, which the driver lists in section order */
static void proc_order(struct proc *p)
{
	p->nsrc = p->ndst = 0;
	for (unsigned int i = 0; i < p->nbufs; i++) {
		unsigned int j = i;

		for (; j && goes_before(&p->info[i], &p->info[p->order[j - 1]]); j--)
			p->order[j] = p->order[j - 1];
		p->order[j] = i;
		p->nsrc += p->info[i].kind == DRM_APPLE_ANE_BUF_INPUT;
		p->ndst += p->info[i].kind == DRM_APPLE_ANE_BUF_OUTPUT;
	}
}

static int proc_alloc(struct proc *p, unsigned int n)
{
	size_t m = n ? n : 1;

	p->nbufs = n;
	p->info = calloc(m, sizeof(*p->info));
	p->bind = calloc(m, sizeof(*p->bind));
	p->bo = calloc(m, sizeof(*p->bo));
	p->order = calloc(m, sizeof(*p->order));
	return p->info && p->bind && p->bo && p->order ? 0 : -ENOMEM;
}

/* the procedure's buffers from the driver, a mapped buffer object for each, and a syncobj */
static int proc_setup(struct ane_nn *nn, uint32_t proc, struct proc *p)
{
	struct drm_apple_ane_program_info pi = { .program = nn->program, .procedure = proc };
	struct drm_syncobj_create sc = { 0 };
	struct ane *dev = nn->dev;
	int r;

	/* no bufs: the count only */
	r = xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_PROGRAM_INFO, &pi);
	if (r)
		return r;
	r = proc_alloc(p, pi.count);
	if (r)
		goto err;
	pi.bufs = (uintptr_t)p->info;
	r = xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_PROGRAM_INFO, &pi);
	if (!r && pi.count != p->nbufs)
		r = -EIO;
	if (r)
		goto err;
	for (unsigned int i = 0; i < p->nbufs; i++) {
		r = bo_create(dev, p->info[i].size, &p->bo[i]);
		if (r)
			goto err;
		p->bind[i].index = p->info[i].index;
		p->bind[i].handle = p->bo[i].handle;
	}
	proc_order(p);
	r = xioctl(dev->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc);
	if (r)
		goto err;
	p->sync = sc.handle;
	p->ready = true;
	return 0;
err:
	proc_release(dev, p);
	return r;
}

static int get_proc(struct ane_nn *nn, int proc, struct proc **out)
{
	struct proc *p;
	int r;

	if (proc < 0 || (uint32_t)proc >= nn->nproc)
		return -EINVAL;
	p = &nn->proc[proc];
	if (!p->ready) {
		r = proc_setup(nn, (uint32_t)proc, p);
		if (r)
			return r;
	}
	*out = p;
	return 0;
}

/* procedure PROC's input (OUT false) or output I: its procedure and its position in info */
static int buf_at(struct ane_nn *nn, int proc, bool out, int i, struct proc **pp, unsigned int *k)
{
	struct proc *p;
	int r;

	r = get_proc(nn, proc, &p);
	if (r)
		return r;
	if (i < 0 || (unsigned int)i >= (out ? p->ndst : p->nsrc))
		return -EINVAL;
	*pp = p;
	*k = p->order[(out ? p->nsrc : 0) + (unsigned int)i];
	return 0;
}

static int buf_count(struct ane_nn *nn, int proc, bool out)
{
	struct proc *p;
	int r;

	r = get_proc(nn, proc, &p);
	if (r)
		return r;
	return (int)(out ? p->ndst : p->nsrc);
}

static ssize_t buf_size(struct ane_nn *nn, int proc, bool out, int i)
{
	struct proc *p;
	unsigned int k;
	int r = buf_at(nn, proc, out, i, &p, &k);

	return r ? r : (ssize_t)p->bo[k].size;
}

static int buf_index(struct ane_nn *nn, int proc, bool out, int i)
{
	struct proc *p;
	unsigned int k;
	int r = buf_at(nn, proc, out, i, &p, &k);

	return r ? r : (int)p->info[k].index;
}

static void *buf_map(struct ane_nn *nn, int proc, bool out, int i)
{
	struct proc *p;
	unsigned int k;

	return buf_at(nn, proc, out, i, &p, &k) ? NULL : p->bo[k].map;
}

/* the buffer object of input or output I, if it holds LEN bytes */
static int buf_fit(struct ane_nn *nn, int proc, bool out, int i, size_t len, struct bo **bo)
{
	struct proc *p;
	unsigned int k;
	int r = buf_at(nn, proc, out, i, &p, &k);

	if (r)
		return r;
	if (len > p->bo[k].size)
		return -EINVAL;
	*bo = &p->bo[k];
	return 0;
}

int ane_src_count(struct ane_nn *nn, int proc)
{
	return buf_count(nn, proc, false);
}

int ane_dst_count(struct ane_nn *nn, int proc)
{
	return buf_count(nn, proc, true);
}

ssize_t ane_src_size(struct ane_nn *nn, int proc, int i)
{
	return buf_size(nn, proc, false, i);
}

ssize_t ane_dst_size(struct ane_nn *nn, int proc, int i)
{
	return buf_size(nn, proc, true, i);
}

int ane_src_index(struct ane_nn *nn, int proc, int i)
{
	return buf_index(nn, proc, false, i);
}

int ane_dst_index(struct ane_nn *nn, int proc, int i)
{
	return buf_index(nn, proc, true, i);
}

void *ane_src_ptr(struct ane_nn *nn, int proc, int i)
{
	return buf_map(nn, proc, false, i);
}

const void *ane_dst_ptr(struct ane_nn *nn, int proc, int i)
{
	return buf_map(nn, proc, true, i);
}

int ane_send(struct ane_nn *nn, int proc, int i, const void *buf, size_t len)
{
	struct bo *bo;
	int r = buf_fit(nn, proc, false, i, len, &bo);

	if (!r && len)
		memcpy(bo->map, buf, len);
	return r;
}

int ane_read(struct ane_nn *nn, int proc, int i, void *buf, size_t len)
{
	struct bo *bo;
	int r = buf_fit(nn, proc, true, i, len, &bo);

	if (!r && len)
		memcpy(buf, bo->map, len);
	return r;
}

static int64_t deadline_ns(int timeout_ms)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return ((int64_t)t.tv_sec * 1000000000) + t.tv_nsec + ((int64_t)timeout_ms * 1000000);
}

/* wait for the procedure's last run until DEADLINE (CLOCK_MONOTONIC, ns) */
static int wait_run(struct ane *dev, struct proc *p, int64_t deadline)
{
	struct drm_syncobj_wait w = {
		.handles = (uintptr_t)&p->sync,
		.count_handles = 1,
		.timeout_nsec = deadline,
	};
	int r;

	r = xioctl(dev->fd, DRM_IOCTL_SYNCOBJ_WAIT, &w);
	p->busy = r == -ETIME;
	return r;
}

/* the error of the signalled fence in SYNC, from its sync file: 0 or a negative errno */
static int fence_error(struct ane *dev, uint32_t sync)
{
	struct drm_syncobj_handle h = {
		.handle = sync,
		.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
		.fd = -1,
	};
	struct sync_file_info si = { 0 };
	int r;

	r = xioctl(dev->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h);
	if (r)
		return r;
	r = xioctl(h.fd, SYNC_IOC_FILE_INFO, &si);
	close(h.fd);
	if (r)
		return r;
	if (si.status == 1)
		return 0;
	return si.status < 0 && si.status > -4096 ? si.status : -EIO;
}

int ane_run(struct ane_nn *nn, int proc, int timeout_ms)
{
	struct drm_apple_ane_submit s = { 0 };
	struct ane *dev = nn->dev;
	struct proc *p;
	int64_t end;
	int r;

	r = get_proc(nn, proc, &p);
	if (r)
		return r;
	end = deadline_ns(timeout_ms > 0 ? timeout_ms : DEFAULT_TIMEOUT_MS);
	/* a timed-out run must end before this one's buffers are touched; its result is its own */
	if (p->busy && wait_run(dev, p, end) == -ETIME)
		return -ETIME;
	/* nothing of an earlier run shows through what the engine writes */
	for (unsigned int i = 0; i < p->nbufs; i++)
		if (p->info[i].kind != DRM_APPLE_ANE_BUF_INPUT)
			memset(p->bo[i].map, 0, p->bo[i].size);
	s.program = nn->program;
	s.procedure = (uint32_t)proc;
	s.buf_count = p->nbufs;
	s.bufs = (uintptr_t)p->bind;
	s.out_sync = p->sync;
	r = xioctl(dev->fd, DRM_IOCTL_APPLE_ANE_SUBMIT, &s);
	if (!r)
		r = wait_run(dev, p, end);
	if (!r)
		r = fence_error(dev, p->sync);
	return r;
}
