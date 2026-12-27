# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

if (LLAMA_BUILD_SERVER)
    add_subdirectory(cli)
    add_subdirectory(server)
endif()
add_subdirectory(mtmd)
if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # builds per-emotion steering vectors (affect -> forward-pass steering)
    add_subdirectory(cvector-generator)
endif()
