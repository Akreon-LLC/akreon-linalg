# Copyright © 2025-2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

execute_process(COMMAND "${TEST_EXE}" --benchmark
  OUTPUT_VARIABLE results COMMAND_ERROR_IS_FATAL ANY)
# Record the actual run time even in a reproducible build environment.
unset(ENV{SOURCE_DATE_EPOCH})
string(TIMESTAMP timestamp "%Y%m%dT%H%M%S%fZ" UTC)
file(MAKE_DIRECTORY "${REPORT_DIR}")
set(report "${REPORT_DIR}/structured-${timestamp}.txt")
file(WRITE "${report}" "UTC=${timestamp} compiler=${COMPILER} config=${CONFIG}\n${results}")
message(STATUS "Structured verification and timings saved to ${report}")
