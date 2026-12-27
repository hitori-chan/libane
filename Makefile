# SPDX-License-Identifier: LGPL-2.1-or-later
# libane: make; make install PREFIX=/usr DESTDIR=...
# Needs the kernel's uAPI headers (linux-api-headers: <drm/drm.h>, <linux/sync_file.h>).
CC      ?= cc
CFLAGS  ?= -O2 -g
# the build's own flags, apart so that CFLAGS given to make add to them; apple_ane_accel.h
# includes "drm.h" as the kernel's uAPI headers do
ANE_CFLAGS = -std=gnu11 -Wall -Wextra -Wno-unused-parameter -fPIC -idirafter /usr/include/drm
PREFIX  ?= /usr/local
LIBDIR  ?= $(PREFIX)/lib
INCDIR  ?= $(PREFIX)/include
VERSION := $(shell awk '$$2 == "ANE_VERSION" { gsub(/"/, "", $$3); print $$3 }' ane.h)
SOVER    = 0
LIB      = libane.so.$(VERSION)
HEADERS  = ane.h ane_internal.h apple_ane_accel.h

# SAN=1: the tests and the provider built with AddressSanitizer and UBSan, under names of their own
ifdef SAN
SAN_CFLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
SUFFIX     = -san
endif

all: $(LIB) libane.a libane.pc

ane.o: ane.c $(HEADERS)
	$(CC) $(ANE_CFLAGS) $(CPPFLAGS) $(CFLAGS) -c -o $@ ane.c

libane.a: ane.o
	$(AR) rcs $@ $^

$(LIB): ane.o
	$(CC) $(ANE_CFLAGS) $(CFLAGS) $(LDFLAGS) -shared -Wl,-soname,libane.so.$(SOVER) -o $@ $^
	ln -sf $@ libane.so.$(SOVER)
	ln -sf $@ libane.so

libane.pc: Makefile ane.h
	printf '%s\n' 'prefix=$(PREFIX)' 'libdir=$(LIBDIR)' 'includedir=$(INCDIR)' '' \
	  'Name: libane' 'Description: The Apple Neural Engine through the Linux accel driver apple-ane' \
	  'Version: $(VERSION)' 'Libs: -L$${libdir} -lane' 'Cflags: -I$${includedir}' > $@

# make check [MODELS="dir..."] [SAN=1]: a model directory holds model.hwx and model.json
MODELS  ?=
TEST     = test/test$(SUFFIX)

$(TEST): test/test.c ane.c $(HEADERS)
	$(CC) $(ANE_CFLAGS) $(CPPFLAGS) $(CFLAGS) $(SAN_CFLAGS) $(LDFLAGS) -o $@ test/test.c ane.c \
	  -lpthread

check: all $(TEST)
	$(TEST) $(MODELS)
	ANE_LIB=$(CURDIR)/$(LIB) python3 test/test_ane.py $(firstword $(MODELS))

# make ort [ORT_INC=...]: the ONNX Runtime plugin execution provider, libane in it. It needs ONNX
# Runtime's C headers (1.24 or later) only: ONNX Runtime hands it its API at load.
ORT_INC ?= /usr/include/onnxruntime
ORT_EP   = ort/libonnxruntime_ane$(SUFFIX).so

ort: $(ORT_EP)

$(ORT_EP): ort/ane_ep.c ort/ane_ep.map ane.c $(HEADERS)
	$(CC) $(ANE_CFLAGS) -fvisibility=hidden -I$(ORT_INC) $(CPPFLAGS) $(CFLAGS) $(SAN_CFLAGS) \
	  $(LDFLAGS) -shared -Wl,--version-script=ort/ane_ep.map -o $@ ort/ane_ep.c ane.c -lpthread

# make check-ort [MODELS="dir..."] [SAN=1]: through onnxruntime's and onnx's Python packages. With
# SAN=1 the sanitized provider runs in Python with libasan preloaded and leaks unchecked (Python's)
ifdef SAN
ORT_RUN = LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 ANE_ORT_SAN=1
endif
check-ort: $(ORT_EP)
	ANE_ORT_EP=$(CURDIR)/$(ORT_EP) $(ORT_RUN) python3 test/test_ort.py $(MODELS)

# make check-anecc: the compiler's programs in the simulator, and on the engine where there is one
check-anecc: $(ORT_EP)
	ANE_ORT_EP=$(CURDIR)/$(ORT_EP) $(ORT_RUN) python3 test/test_anecc.py

lint:
	clang-format --dry-run --Werror ane.c ane.h ane_internal.h test/test.c ort/ane_ep.c \
	  macos/anehwx.m
	clang-tidy --quiet ane.c test/test.c -- $(ANE_CFLAGS)
	if [ -f $(ORT_INC)/onnxruntime_ep_c_api.h ]; then \
	  clang-tidy --quiet ort/ane_ep.c -- $(ANE_CFLAGS) -I$(ORT_INC); \
	else echo "lint: no $(ORT_INC)/onnxruntime_ep_c_api.h: ort/ane_ep.c not checked"; fi
	ruff format --check python test ort
	ruff check python test ort

install: all
	install -d $(DESTDIR)$(LIBDIR)/pkgconfig $(DESTDIR)$(INCDIR)
	install -m755 $(LIB) $(DESTDIR)$(LIBDIR)/
	ln -sf $(LIB) $(DESTDIR)$(LIBDIR)/libane.so.$(SOVER)
	ln -sf $(LIB) $(DESTDIR)$(LIBDIR)/libane.so
	install -m644 libane.a $(DESTDIR)$(LIBDIR)/
	install -m644 libane.pc $(DESTDIR)$(LIBDIR)/pkgconfig/
	install -m644 ane.h $(DESTDIR)$(INCDIR)/

install-ort: $(ORT_EP)
	$(if $(SAN),$(error install-ort with SAN=1: the sanitized provider is for tests))
	install -d $(DESTDIR)$(LIBDIR)
	install -m755 $(ORT_EP) $(DESTDIR)$(LIBDIR)/

clean:
	rm -f *.o *.a *.so *.so.* *.pc test/test test/test-san ort/*.so

.PHONY: all check ort check-ort check-anecc lint install install-ort clean
