if(NOT DEFINED INPUT_FILE OR NOT EXISTS "${INPUT_FILE}")
    message(FATAL_ERROR "INPUT_FILE does not exist: ${INPUT_FILE}")
endif()
if(NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "OUTPUT_FILE was not provided")
endif()

file(READ "${INPUT_FILE}" _binary_hex HEX)
string(REGEX REPLACE "(..)" "0x\\1," _binary_bytes "${_binary_hex}")
file(WRITE "${OUTPUT_FILE}"
    "#include <cstddef>\n\n"
    "namespace bgrp::detail {\n"
    "alignas(8) extern const unsigned char bgrp_device_optixir[] = {${_binary_bytes}};\n"
    "extern const std::size_t bgrp_device_optixir_size = sizeof(bgrp_device_optixir);\n"
    "}  // namespace bgrp::detail\n")
