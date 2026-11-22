// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * libane's tests, in TAP: test [MODEL...], a MODEL being a .hwx or a directory holding model.hwx.
 *
 * Without an apple-ane node only the device-free checks run. With one, each program adds: the
 * API's contracts and errors, reruns that match bit for bit, recovery from a run that times out,
 * load-run-free cycles that leak no descriptor or memory, and runs from several threads at once.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../ane.h"

#define CYCLES	     100
#define THREADS	     4
#define THREAD_RUNS  50
#define TIMEOUT_TRYS 500

#ifdef __SANITIZE_ADDRESS__
#define SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SANITIZED 1
#endif
#endif
#ifndef SANITIZED
#define SANITIZED 0
#endif

/* a program under test, and procedure 0's outputs on the seed-0 inputs */
struct model {
	const char *name;
	char path[4096];
	struct ane *dev;
	void *hwx;
	size_t size;
	struct ane_nn *nn;
	unsigned char *ref;
	size_t nref;
};

static int tests, failed;

static int ok(int cond, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static int ok(int cond, const char *fmt, ...)
{
	va_list ap;

	tests++;
	if (!cond)
		failed++;
	printf("%sok %d - ", cond ? "" : "not ", tests);
	va_start(ap, fmt);
	vprintf(fmt, ap);
	va_end(ap);
	putchar('\n');
	fflush(stdout);
	return cond;
}

static void skip(const char *what, const char *why)
{
	tests++;
	printf("ok %d - %s # SKIP %s\n", tests, what, why);
}

static int count_fds(void)
{
	DIR *d = opendir("/proc/self/fd");
	struct dirent *e;
	int n = 0;

	if (!d)
		return -1;
	while ((e = readdir(d)))
		n += e->d_name[0] != '.';
	closedir(d);
	return n - 1; /* the DIR's own */
}

static long rss_kb(void)
{
	FILE *f = fopen("/proc/self/status", "r");
	char line[256];
	long kb = -1;

	if (!f)
		return -1;
	while (fgets(line, sizeof(line), f))
		if (strncmp(line, "VmRSS:", 6) == 0) {
			kb = strtol(line + 6, NULL, 10);
			break;
		}
	fclose(f);
	return kb;
}

static void *slurp(const char *path, size_t *size)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	unsigned char *buf = NULL;
	struct stat st;
	size_t n = 0;

	*size = 0;
	if (fd < 0)
		return NULL;
	if (fstat(fd, &st) == 0 && st.st_size > 0)
		buf = malloc((size_t)st.st_size);
	while (buf && n < (size_t)st.st_size) {
		ssize_t got = read(fd, buf + n, (size_t)st.st_size - n);

		if (got <= 0) {
			free(buf);
			buf = NULL;
		} else {
			n += (size_t)got;
		}
	}
	close(fd);
	if (buf)
		*size = n;
	return buf;
}

/* inputs from a pattern of float16 values, shifted by SEED */
static void fill(struct ane_nn *nn, int proc, unsigned int seed)
{
	static const uint16_t pat[] = { 0x0000, 0x3c00, 0xbc00, 0x3800, 0xb800, 0x3400, 0x4000 };
	int n = ane_src_count(nn, proc);

	for (int i = 0; i < n; i++) {
		uint16_t *h = ane_src_ptr(nn, proc, i);
		size_t m = (size_t)ane_src_size(nn, proc, i) / 2;

		for (size_t k = 0; k < m; k++)
			h[k] = pat[(k + seed) % (sizeof(pat) / sizeof(pat[0]))];
	}
}

/* the outputs' bytes, end to end */
static unsigned char *snap(struct ane_nn *nn, int proc, size_t *len)
{
	int n = ane_dst_count(nn, proc);
	size_t total = 0, at = 0;
	unsigned char *buf;

	for (int i = 0; i < n; i++)
		total += (size_t)ane_dst_size(nn, proc, i);
	buf = malloc(total ? total : 1);
	if (!buf)
		abort();
	for (int i = 0; i < n; i++) {
		size_t s = (size_t)ane_dst_size(nn, proc, i);

		memcpy(buf + at, ane_dst_ptr(nn, proc, i), s);
		at += s;
	}
	*len = total;
	return buf;
}

static int same(const unsigned char *a, size_t na, const unsigned char *b, size_t nb)
{
	return na == nb && memcmp(a, b, na) == 0;
}

/* whether procedure 0 of NN runs on the seed-0 inputs with outputs equal to M's reference */
static int matches(const struct model *m, struct ane_nn *nn)
{
	unsigned char *y;
	size_t ny;
	int r;

	fill(nn, 0, 0);
	if (ane_run(nn, 0, 0))
		return 0;
	y = snap(nn, 0, &ny);
	r = same(y, ny, m->ref, m->nref);
	free(y);
	return r;
}

static void device_free(void)
{
	const char *node = getenv("ANE_DEVICE");
	char *env = node ? strdup(node) : NULL;
	struct ane *dev = (struct ane *)1;

	ok(ane_open(&dev, "/nonexistent/accel0") == -ENOENT && !dev,
	   "ane_open: a missing node is -ENOENT");
	dev = (struct ane *)1;
	ok(ane_open(&dev, "/dev/null") == -ENODEV && !dev,
	   "ane_open: a node not apple-ane's is -ENODEV");
	setenv("ANE_DEVICE", "/nonexistent/accel0", 1);
	ok(ane_open(&dev, NULL) == -ENOENT, "ane_open: $ANE_DEVICE is used");
	ok(ane_open(&dev, "/dev/null") == -ENODEV,
	   "ane_open: a node given goes before $ANE_DEVICE");
	if (env)
		setenv("ANE_DEVICE", env, 1);
	else
		unsetenv("ANE_DEVICE");
	free(env);
	ane_free(NULL);
	ane_close(NULL);
	ok(1, "ane_free(NULL) and ane_close(NULL) are no-ops");
}

static void open_cycles(void)
{
	struct ane *dev;
	int fd0 = count_fds();

	for (int i = 0; i < CYCLES; i++)
		if (ane_open(&dev, NULL) == 0)
			ane_close(dev);
	ok(count_fds() == fd0, "ane_open and ane_close %d times leak no descriptor", CYCLES);
}

/* ane_load of PATH fails with ERR and sets the program to NULL */
static int load_fails(struct ane *dev, const char *path, int err)
{
	struct ane_nn *nn = (struct ane_nn *)1;

	return ane_load(dev, path, &nn) == err && !nn;
}

/* ane_load_mem of SIZE bytes at HWX fails and sets the program to NULL: the error, or 0 */
static int load_mem_error(struct ane *dev, const void *hwx, size_t size)
{
	struct ane_nn *nn = (struct ane_nn *)1;
	int r = ane_load_mem(dev, hwx, size, &nn);

	if (!r)
		ane_free(nn);
	return r < 0 && !nn ? r : 0;
}

static void load_errors(struct ane *dev)
{
	char tmp[] = "/tmp/libane-test-XXXXXX", fifo[sizeof(tmp) + 5];
	unsigned char junk[4096];
	int fd, r;

	ok(load_fails(dev, "/nonexistent.hwx", -ENOENT), "ane_load: a missing file is -ENOENT");
	ok(load_fails(dev, "/", -EINVAL), "ane_load: a directory is -EINVAL");
	ok(load_fails(dev, "/dev/null", -EINVAL), "ane_load: a device node is -EINVAL");
	fd = mkstemp(tmp);
	if (fd >= 0) {
		close(fd);
		ok(load_fails(dev, tmp, -EINVAL), "ane_load: an empty file is -EINVAL");
		snprintf(fifo, sizeof(fifo), "%s.fifo", tmp);
		if (mkfifo(fifo, 0600) == 0) {
			ok(load_fails(dev, fifo, -EINVAL), "ane_load: a FIFO is -EINVAL, at once");
			unlink(fifo);
		}
		unlink(tmp);
	}
	ok(load_mem_error(dev, NULL, 16) == -EINVAL, "ane_load_mem: NULL is -EINVAL");
	ok(load_mem_error(dev, junk, 0) == -EINVAL, "ane_load_mem: 0 bytes is -EINVAL");
	memset(junk, 0xa5, sizeof(junk));
	r = load_mem_error(dev, junk, sizeof(junk));
	ok(r == -EINVAL, "ane_load_mem: 4 KiB of junk is -EINVAL (%d)", r);
}

static void check_refused(const struct model *m)
{
	int r;

	r = load_mem_error(m->dev, m->hwx, m->size / 2);
	ok(r < 0, "%s: the first half of the .hwx is refused (%d)", m->name, r);
	r = load_mem_error(m->dev, m->hwx, 64);
	ok(r < 0, "%s: its first 64 bytes are refused (%d)", m->name, r);
}

/* inputs and outputs: mapped, whole pages, numbered by index */
static int buffers_sound(struct ane_nn *nn, int proc, int out, int n)
{
	long page = sysconf(_SC_PAGESIZE);
	int last = -1;

	for (int i = 0; i < n; i++) {
		ssize_t s = out ? ane_dst_size(nn, proc, i) : ane_src_size(nn, proc, i);
		int x = out ? ane_dst_index(nn, proc, i) : ane_src_index(nn, proc, i);
		const void *p = out ? ane_dst_ptr(nn, proc, i) : ane_src_ptr(nn, proc, i);

		if (s <= 0 || s % page || x <= last || !p)
			return 0;
		last = x;
	}
	return 1;
}

static void check_copies(const struct model *m, int p)
{
	ssize_t s = ane_src_size(m->nn, p, 0);
	unsigned char *big = calloc(1, (size_t)s + 1);

	if (!big)
		abort();
	ok(ane_send(m->nn, p, 0, big, (size_t)s + 1) == -EINVAL &&
		   ane_read(m->nn, p, 0, big, (size_t)ane_dst_size(m->nn, p, 0) + 1) == -EINVAL,
	   "%s: ane_send and ane_read past a buffer's end are -EINVAL", m->name);
	ok(ane_send(m->nn, p, 0, NULL, 0) == 0 && ane_read(m->nn, p, 0, NULL, 0) == 0,
	   "%s: ane_send and ane_read of 0 bytes take no buffer", m->name);
	memset(big, 0x5a, (size_t)s);
	ok(ane_send(m->nn, p, 0, big, (size_t)s) == 0 &&
		   memcmp(ane_src_ptr(m->nn, p, 0), big, (size_t)s) == 0,
	   "%s: ane_send writes the mapping", m->name);
	free(big);
}

static void check_contracts(const struct model *m, int procs)
{
	struct ane_nn *nn = m->nn;
	char buf[8];

	for (int p = 0; p < procs; p++) {
		int ns = ane_src_count(nn, p), nd = ane_dst_count(nn, p);

		ok(ns >= 0 && nd >= 1 && buffers_sound(nn, p, 0, ns) && buffers_sound(nn, p, 1, nd),
		   "%s: procedure %d: %d inputs, %d outputs, mapped, whole pages, by index",
		   m->name, p, ns, nd);
		if (ns > 0)
			check_copies(m, p);
	}
	ok(ane_src_count(nn, -1) == -EINVAL && ane_dst_count(nn, procs) == -EINVAL &&
		   ane_run(nn, procs, 0) == -EINVAL,
	   "%s: a procedure out of range is -EINVAL", m->name);
	ok(ane_src_size(nn, 0, -1) == -EINVAL &&
		   ane_dst_index(nn, 0, ane_dst_count(nn, 0)) == -EINVAL &&
		   !ane_src_ptr(nn, 0, ane_src_count(nn, 0)) && !ane_dst_ptr(nn, 0, -1) &&
		   ane_read(nn, 0, ane_dst_count(nn, 0), buf, 1) == -EINVAL,
	   "%s: a buffer out of range is -EINVAL or NULL", m->name);
}

/* procedure 0's first run gives the reference; reruns, other inputs and procedures follow */
static void check_runs(struct model *m, int procs)
{
	struct ane_nn *nn = m->nn, *nn2;
	unsigned char *y;
	size_t ny;
	int r;

	fill(nn, 0, 0);
	r = ane_run(nn, 0, 0);
	ok(r == 0, "%s: a run (%d)", m->name, r);
	m->ref = snap(nn, 0, &m->nref);
	for (int i = 0; i < ane_dst_count(nn, 0); i++)
		memset((void *)ane_dst_ptr(nn, 0, i), 0xff, (size_t)ane_dst_size(nn, 0, i));
	ok(matches(m, nn), "%s: a rerun over scribbled outputs matches bit for bit", m->name);
	fill(nn, 0, 3);
	r = ane_run(nn, 0, 0);
	y = snap(nn, 0, &ny);
	ok(r == 0 && !same(y, ny, m->ref, m->nref), "%s: other inputs give other outputs", m->name);
	free(y);
	if (ane_dst_count(nn, 0) > 0) {
		size_t s = (size_t)ane_dst_size(nn, 0, 0);
		unsigned char *c = malloc(s);

		ok(c && ane_read(nn, 0, 0, c, s) == 0 && memcmp(c, ane_dst_ptr(nn, 0, 0), s) == 0,
		   "%s: ane_read copies the mapping", m->name);
		free(c);
	}
	for (int p = 1; p < procs; p++) {
		fill(nn, p, 0);
		r = ane_run(nn, p, 0);
		ok(r == 0, "%s: procedure %d runs (%d)", m->name, p, r);
	}
	r = ane_load_mem(m->dev, m->hwx, m->size, &nn2);
	ok(r == 0 && matches(m, nn2), "%s: ane_load_mem's program runs the same (%d)", m->name, r);
	ane_free(nn2);
}

/* a 1 ms timeout, tried until a run outlasts it: 1 if one did, 0 if none, or a run's error */
static int time_out(struct ane_nn *nn)
{
	for (int t = 0; t < TIMEOUT_TRYS; t++) {
		int r;

		fill(nn, 0, 0);
		r = ane_run(nn, 0, 1);
		if (r)
			return r == -ETIME ? 1 : r;
	}
	return 0;
}

static void check_timeout(const struct model *m)
{
	struct ane_nn *nn;
	int r, hit;

	r = time_out(m->nn);
	if (r < 0) {
		ok(0, "%s: a 1 ms run failed (%d)", m->name, r);
		return;
	}
	if (!r) {
		skip("after -ETIME, the next run waits and matches", "every run ended within 1 ms");
		return;
	}
	ok(matches(m, m->nn), "%s: after -ETIME, the next run waits and matches", m->name);
	r = ane_load_mem(m->dev, m->hwx, m->size, &nn);
	hit = r ? 0 : time_out(nn);
	ane_free(nn);
	ok(!r && hit >= 0, "%s: ane_free() with a run still going (%s)", m->name,
	   hit > 0 ? "it timed out" : "none timed out");
}

/* load-run-free cycles; the first warms up the allocator */
static void check_cycles(const struct model *m)
{
	struct ane_nn *nn;
	int bad = 0, fd0;
	long rss0, grew;

	if (!ane_load_mem(m->dev, m->hwx, m->size, &nn))
		ane_free(nn);
	fd0 = count_fds();
	rss0 = rss_kb();
	for (int c = 0; c < CYCLES; c++) {
		if (ane_load_mem(m->dev, m->hwx, m->size, &nn)) {
			bad++;
			continue;
		}
		bad += !matches(m, nn);
		ane_free(nn);
	}
	grew = rss_kb() - rss0;
	ok(!bad, "%s: %d load-run-free cycles match", m->name, CYCLES);
	ok(count_fds() == fd0, "%s: no descriptor leaks over the cycles (%d)", m->name, fd0);
	if (SANITIZED)
		skip("memory over the cycles",
		     "ASan's quarantine holds freed memory; LeakSanitizer checks");
	else
		ok(grew < 2048, "%s: memory over the cycles: %+ld KiB", m->name, grew);
}

struct job {
	const struct model *m;
	struct ane *dev; /* NULL: the thread opens its own */
	int bad;
};

static void *worker(void *arg)
{
	struct job *j = arg;
	struct ane *dev = j->dev;
	struct ane_nn *nn;

	if (!dev && ane_open(&dev, NULL)) {
		j->bad = THREAD_RUNS;
		return NULL;
	}
	if (ane_load_mem(dev, j->m->hwx, j->m->size, &nn)) {
		j->bad = THREAD_RUNS;
	} else {
		for (int k = 0; k < THREAD_RUNS; k++)
			j->bad += !matches(j->m, nn);
		ane_free(nn);
	}
	if (!j->dev)
		ane_close(dev);
	return NULL;
}

/* N threads, each with a program of its own, on DEV or on devices of their own */
static int threads(const struct model *m, struct ane *dev, int n)
{
	pthread_t t[THREADS];
	struct job j[THREADS];
	int bad = 0;

	for (int i = 0; i < n; i++) {
		j[i] = (struct job){ .m = m, .dev = dev };
		if (pthread_create(&t[i], NULL, worker, &j[i]))
			abort();
	}
	for (int i = 0; i < n; i++) {
		pthread_join(t[i], NULL);
		bad += j[i].bad;
	}
	return bad;
}

static void check_threads(const struct model *m)
{
	int bad;

	bad = threads(m, m->dev, THREADS);
	ok(!bad, "%s: %d threads on one device, %d runs each, all match (%d bad)", m->name, THREADS,
	   THREAD_RUNS, bad);
	bad = threads(m, NULL, 2);
	ok(!bad, "%s: 2 threads on devices of their own, all match (%d bad)", m->name, bad);
}

static void check_model(struct ane *dev, const char *arg)
{
	struct model m = { .name = arg, .dev = dev };
	struct stat st;
	int r, procs;

	if (stat(arg, &st) == 0 && S_ISDIR(st.st_mode))
		snprintf(m.path, sizeof(m.path), "%s/model.hwx", arg);
	else
		snprintf(m.path, sizeof(m.path), "%s", arg);
	m.hwx = slurp(m.path, &m.size);
	if (!ok(m.hwx != NULL, "%s: read %s", m.name, m.path))
		return;
	check_refused(&m);
	r = ane_load(dev, m.path, &m.nn);
	if (ok(r == 0, "%s: ane_load (%d)", m.name, r)) {
		procs = ane_procs(m.nn);
		ok(procs >= 1, "%s: %d procedures", m.name, procs);
		check_contracts(&m, procs);
		check_runs(&m, procs);
		check_timeout(&m);
		check_cycles(&m);
		check_threads(&m);
		ane_free(m.nn);
	}
	free(m.ref);
	free(m.hwx);
}

int main(int argc, char **argv)
{
	struct ane *dev;
	int r;

	device_free();
	r = ane_open(&dev, NULL);
	if (r) {
		printf("# no usable apple-ane node (%s): the device's checks skipped\n",
		       strerror(-r));
		printf("1..%d\n", tests);
		return failed != 0;
	}
	ane_close(dev);
	open_cycles();
	r = ane_open(&dev, NULL);
	if (!ok(r == 0, "ane_open (%d)", r))
		return 1;
	load_errors(dev);
	for (int i = 1; i < argc; i++)
		check_model(dev, argv[i]);
	if (argc < 2)
		skip("the program checks", "no MODEL given");
	ane_close(dev);
	printf("1..%d\n", tests);
	if (failed)
		printf("# %d of %d failed\n", failed, tests);
	return failed != 0;
}
