/* Cross-build shim for Mach-O (Darwin processes on FreeBSD): Linux _IOC_*
 * decoders over Darwin's <sys/ioccom.h>, whose encoding is the BSD one
 * (IOC_DIRMASK, 13-bit IOCPARM_LEN), as in freebsd_ioc.h. Darwin has its own
 * CLOCK_MONOTONIC_RAW, so unlike freebsd_ioc.h this defines no clock id. */
#if defined(__APPLE__) && !defined(__ASSEMBLER__)
#include <sys/ioccom.h>
#ifndef _IOC_DIR
#define _IOC_DIR(x)  ((x) & IOC_DIRMASK)
#define _IOC_TYPE(x) (((x) >> 8) & 0xff)
#define _IOC_NR(x)   ((x) & 0xff)
#define _IOC_SIZE(x) IOCPARM_LEN(x)
#endif
#endif
