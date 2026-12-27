add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
# low-power waits (main.cpp): libcuda.so's sched_yield() calls bind to the executable's WFET implementation
target_link_options(dsgb10_rank PRIVATE "LINKER:--export-dynamic-symbol=sched_yield")
