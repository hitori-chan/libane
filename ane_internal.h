/* SPDX-License-Identifier: LGPL-2.1-or-later */
/* libane's calls for the ONNX Runtime provider, which links ane.c in; not installed */
#ifndef ANE_INTERNAL_H
#define ANE_INTERNAL_H

#include "ane.h"

/* ane_load() of an open file: FD's bytes from offset 0; -EINVAL unless a regular file */
__attribute__((visibility("hidden"))) int ane_load_fd(struct ane *dev, int fd, struct ane_nn **out);

#endif
