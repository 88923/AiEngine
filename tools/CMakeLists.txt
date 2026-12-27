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
