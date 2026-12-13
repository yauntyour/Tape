# Numbered examples. Enable with -DTAPE_BUILD_EXAMPLES=ON.
foreach(i 1 2 3 4 5)
    add_executable(tape_example${i} example${i}.cpp)
    target_link_libraries(tape_example${i} PRIVATE Tape::Tape)
    target_include_directories(tape_example${i} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
message(STATUS "Tape: examples enabled (tape_example1..5)")
