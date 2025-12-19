/*
* Vector addition with multiple tasklets
*
*/
#include <stdint.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <perfcounter.h>
#include <barrier.h>
#include <stdio.h>
#include <assert.h>
#include "../support/common.h"

#define MOD 8650753

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

// Barrier
BARRIER_INIT(my_barrier, NR_TASKLETS);

extern int main_kernel1(void);

int (*kernels[nr_kernels])(void) = {main_kernel1};

int main(void) { 
    // Kernel
    return kernels[DPU_INPUT_ARGUMENTS.kernel](); 
}

int32_t* read_cache;// WRAM for NTT
int32_t* twiddle_cache;

void __attribute__((noinline)) butterfly(int32_t* p, int32_t* q, int32_t* w, int32_t* result_p, int32_t* result_q) {
    int32_t mul_result = (int32_t)(*q) * (*w);

    int32_t q_w_mod = mul_result % MOD;

    *result_p = (int32_t)(((*p) + q_w_mod) % MOD);
    *result_q = (int32_t)(((*p) - q_w_mod + MOD) % MOD);
}

// main_kernel1
int main_kernel1() {
    unsigned int tasklet_id = me();
    int BUFFER_SIZE = (DPU_INPUT_ARGUMENTS.size >> 2);
    int batch_size = DPU_INPUT_ARGUMENTS.batch_size;

#if PRINT
    printf("tasklet_id = %u\n", tasklet_id);
#endif
    uint32_t input_size = DPU_INPUT_ARGUMENTS.size * batch_size; // Input size per DPU in bytes
    // assert(input_size == 1024);
    uint32_t twiddle_size = DPU_INPUT_ARGUMENTS.transfer_size; // Transfer input size per DPU in bytes
    assert(input_size == batch_size * BUFFER_SIZE * sizeof(int32_t));
    assert(twiddle_size == (BUFFER_SIZE * sizeof(int32_t) / 2));
    
    if (tasklet_id == 0){ // Initialize once the cycle counter
        mem_reset(); // Reset the heap
        twiddle_cache = (uint32_t*) mem_alloc(twiddle_size * sizeof(int32_t));
        read_cache = (int32_t*) mem_alloc(BUFFER_SIZE * sizeof(int32_t));
    }

    // Address of the current processing block in MRAM
    uint32_t point_array = (uint32_t)DPU_MRAM_HEAP_POINTER;
    uint32_t twiddle_array = (uint32_t)(DPU_MRAM_HEAP_POINTER + input_size);
    uint32_t result_array = point_array;
    
    // Barrier
    barrier_wait(&my_barrier);
    
    uint16_t from = tasklet_id * (BUFFER_SIZE / NR_TASKLETS);
    uint16_t to = from + (BUFFER_SIZE / NR_TASKLETS);
    
    // read twiddle
    mram_read((__mram_ptr void*)(twiddle_array + from / 2), (void*)(twiddle_cache + from / 2), (twiddle_size / NR_TASKLETS) * sizeof(int32_t));
   
    for (uint8_t batch_id = 0; batch_id < batch_size; batch_id++) {
        uint32_t batch_addr = BUFFER_SIZE * batch_id + from;
        // read point array
        mram_read((__mram_ptr void*)(point_array + batch_addr), (void*)(read_cache + from), (BUFFER_SIZE / NR_TASKLETS) * sizeof(int32_t));
        barrier_wait(&my_barrier);
        
        // kernel 1: stage = 1, 2, 4, ..., root(BUFFER_SIZE)
        unsigned int stage = 1;
        for (; stage * stage < BUFFER_SIZE; stage = (stage << 1)) {
            for (unsigned int i = from / 2; i < to / 2; i++) {
                uint16_t index = (i / stage) * (2 * stage) + (i % stage);
                uint16_t top = index;
                uint16_t bottom = (index + stage) >= BUFFER_SIZE ? (index + stage - BUFFER_SIZE) : (index + stage);
                int32_t w = twiddle_cache[0]; // Placeholder for twiddle factor
                w = 95;
                int32_t p = read_cache[top];
                int32_t q = read_cache[bottom];
                int32_t result_p, result_q;
                butterfly(&p, &q, &w, &result_p, &result_q);
                read_cache[top] = result_p;
                read_cache[bottom] = result_q;
            }
        }
        barrier_wait(&my_barrier);

        //kernel 2
        uint8_t second_step_size = NR_TASKLETS;
        if (second_step_size > (to-from))   
            second_step_size = to - from;

        for (; stage  < BUFFER_SIZE; stage = (stage << 1)) {
            for (unsigned int i = tasklet_id; i < (BUFFER_SIZE / 2); i += second_step_size) {
                uint16_t index = (i / stage) * (2 * stage) + (i % stage);
                uint16_t top = index;
                uint16_t bottom = (index + stage) >= BUFFER_SIZE ? (index + stage - BUFFER_SIZE) : (index + stage);
                int32_t w = twiddle_cache[0]; // Placeholder for twiddle factor
                w = 95;

                int32_t p = read_cache[top];
                int32_t q = read_cache[bottom];
                int32_t result_p, result_q;
                butterfly(&p, &q, &w, &result_p, &result_q);
                read_cache[top] = result_p;
                read_cache[bottom] = result_q;
            }
        }
        barrier_wait(&my_barrier);

        mram_write((read_cache+from), (__mram_ptr void*)(result_array + batch_addr), BUFFER_SIZE / NR_TASKLETS);
    }
    return 0;
}
