# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

if (LLAMA_BUILD_SERVER)
    # the chat app lives in ui/apps/chat, outside tools/
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
    add_subdirectory(cli)
    add_subdirectory(server)
endif()
add_subdirectory(mtmd)
