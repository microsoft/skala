/**
 * @file
 * @brief SkalaXC C API: status codes and error reporting.
 *
 * Part of the public C API; include <skalaxc/skalaxc.h> to get the whole API.
 */
#pragma once

#include <stdint.h>

#include <skalaxc/skalaxc_export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Status returned by SkalaXC C API functions.
 *
 * A fixed-width integer rather than an enumeration, so its size does not depend
 * on compiler options such as -fshort-enums. Compare it with the values below.
 */
typedef int32_t skalaxc_status_t;

/** @brief Values of skalaxc_status_t. */
enum {
  SKALAXC_SUCCESS = 0,  ///< Success
  SKALAXC_ERROR = 1,    ///< Generic failure (see skalaxc_last_error_message)
  SKALAXC_INVALID_ARGUMENT =
      2  ///< A null pointer, invalid dimension, or invalid enum was passed
};

/**
 * @brief Thread-local message describing the most recent failure on the calling
 * thread.
 *
 * The returned pointer remains valid until the next failure on the same thread.
 * The message is not cleared by later successful calls, so read it only after
 * a call has reported a failure.
 * Long implementation or dependency messages may be truncated. The caller must
 * not modify or free the returned storage.
 * @return Null-terminated error string (empty if no error has occurred).
 */
const char* skalaxc_last_error_message(void) SKALAXC_EXPORT;

/**
 * @brief Set the message returned by skalaxc_last_error_message on this thread.
 *
 * For language bindings that reject an argument before calling into the
 * library and want their diagnostic reported through the same channel. The
 * message is truncated like library messages. NULL clears it.
 * @param message Null-terminated message.
 */
void skalaxc_set_last_error_message(const char* message) SKALAXC_EXPORT;

#ifdef __cplusplus
}  // extern "C"
#endif
