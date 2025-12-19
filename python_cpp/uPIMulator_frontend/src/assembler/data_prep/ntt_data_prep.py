from typing import List, Optional

import numpy as np
import math

from abi.word.immediate import Immediate
from abi.word.representation import Representation
from assembler.data_prep.bin import Bin
from encoder.byte import Byte
from initializer.int_initializer import IntInitializer
from util.config_loader import ConfigLoader

Q = 8650753
twiddle = 95

def mod_pow(exponent):
    return np.int32(pow(twiddle, exponent, Q))

def init_psi(size):
    ROWS = 4
    COLS = 8
    # --- 4x8 행렬 (int32) 초기화 ---
    # matrix = np.zeros((ROWS, COLS), dtype=np.int32)

    # val0 = mod_pow(0)  # 95^0 % MOD = 1
    # matrix[0, :] = val0

    # val2 = mod_pow(2)
    # pattern_row2 = np.array([val0, val2], dtype=np.int32)
    # matrix[1, :] = np.tile(pattern_row2, 4)

    # val4 = mod_pow(4)
    # val6 = mod_pow(6)
    # pattern_row3 = np.array([val0, val2, val4, val6], dtype=np.int32)
    # matrix[2, :] = np.tile(pattern_row3, 2)

    # pattern_row4 = np.array([mod_pow(j) for j in range(COLS)], dtype=np.int32)
    # matrix[3, :] = pattern_row4
    # return matrix
    return np.full(size, twiddle, dtype=np.int32)

# 트위들 팩터: 사용자의 요청대로 모든 연산에 psi[0]만 사용합니다.
# (이전 대화의 BASE=95를 psi[0] 값으로 사용)
psi = init_psi(128)

def butterfly(p, q, w):
    p_long = np.int64(p)
    q_long = np.int64(q)
    w_long = np.int64(w)
    
    q_w_mod = (q_long * w_long) % Q
    
    result_p = (p_long + q_w_mod) % Q
    
    # (p - q_w_mod)가 음수가 될 경우를 대비해 Q를 더해줌
    result_q = (p_long - q_w_mod + Q) % Q
    
    return np.int32(result_p), np.int32(result_q)

def NTT_256(input_data):
    """
    256-point DIT NTT를 수행합니다.
    모든 트위들 팩터는 psi[0]으로 고정됩니다.
    """
    # 입력 배열을 복사하여 원본이 변경되지 않도록 합니다.
    read_cache = np.copy(input_data)
    
    stage = 1
    BUFFER_SIZE = len(input_data)
    
    while stage < BUFFER_SIZE:
        
        # print(f"--- Stage {stage} 처리 중 ---")
        
        # C 코드의 내부 루프 (0 ~ 127)
        for i in range(BUFFER_SIZE // 2):
            
            # 사용자의 요청에 따라 트위들 팩터를 psi[0]으로 고정
            w = psi[0]
            
            # C 코드의 인덱싱 로직 (DIT 인덱싱)
            index = (i // stage) * (2 * stage) + (i % stage)
            top = index
            bottom = index + stage
            
            # C 코드의 버터플라이 연산
            p = read_cache[top]
            q = read_cache[bottom]
                         
            result_p, result_q = butterfly(p, q, w)
            print(f"stage: {stage}, idx: {(top, bottom)} top: {p}, bottom: {q}, twiddle: {twiddle} result_p: {result_p}, result_q: {result_q}")
            # C 코드와 동일하게 "in-place" (원본 배열)에 덮어씁니다.
            read_cache[top] = result_p
            read_cache[bottom] = result_q
                
        # 다음 스테이지로
        stage = stage << 1
        if stage == 16:
            for i in range(0,len(read_cache)):
                print(f"{i}: {read_cache[i]}")
    return read_cache

class NTTDataPrep:
    def __init__(self, num_tasklets: int, data_prep_param: List[int], num_dpus: int):
        print("[peterysh]: NTT data prepare")
        assert 0 < num_tasklets < ConfigLoader.max_num_tasklets()

        self._num_tasklets: int = num_tasklets
        self._num_dpus: int = num_dpus

        # NOTE(bongjoon.hyun@gmail.com): PrIM default buffer size is 2621440
        self._buffer_size: int = data_prep_param[0]  # 256
        self._batch_size: int = data_prep_param[1]
        
        print(f"[peterysh]: data prep param {data_prep_param}")
        self._num_executions: int = 1

        elem_size = 4

        self._is_strong_scaling = True  # True --> strong scaling / False --> weak scaling
        input_size = self._buffer_size if self._is_strong_scaling else self._buffer_size * self._num_dpus

        if (input_size * elem_size) % 8 != 0:
            input_size_8bytes = (input_size // 8) * 8 + 8
        else: # here
            input_size_8bytes = input_size

        input_size_dpu = ((input_size) - 1) // (self._num_dpus) + 1

        if (input_size_dpu * elem_size) % 8 != 0:
            self._input_size_dpu_8bytes = (input_size_dpu // 8) * 8 + 8
        else:
            self._input_size_dpu_8bytes = input_size_dpu

        
        # self._buffer_b = np.zeros((8, 4), dtype=int)
        # for i in range(input_size):
        self._twiddle_size = input_size // 2
        # input array
        self._buffer_a = np.array(range(1, input_size + 1), dtype=np.int32)
        # twiddle factors
        self._buffer_b = init_psi(self._twiddle_size)
        
        # the mock of the result of NTT
        self._buffer_c: List[int] = np.array(range(1, input_size + 1), dtype=np.int32)

        self._twiddle_per_dpu = self._twiddle_size // self._num_dpus
        
        # input size
        self._size: List[int] = [self._input_size_dpu_8bytes * elem_size for _ in range(self._num_dpus - 1)]
        self._size.append((input_size_8bytes - (self._input_size_dpu_8bytes * (self._num_dpus - 1))) * elem_size)
        # twiddle size
        self._transfer_size: List[int] = [self._twiddle_per_dpu * elem_size for _ in range(self._num_dpus)]
        print("[peterysh] size (input array): ", self._size)
        print("[peterysh] transfer size (twiddle): ", self._transfer_size)
        print("[peterysh] batch size: ", self._batch_size)

        self._kernel: List[int] = [0 for _ in range(self._num_dpus)]
        self._batch_size: List[int] = [self._batch_size for _ in range(self._num_dpus)]

    def num_executions(self) -> int:
        return self._num_executions

    def num_dpus(self) -> int:
        return self._num_dpus

    def input_dpu_mram_heap_pointer_name(self, execution: int, dpu_id: int) -> Optional[Bin]:
        assert 0 <= execution < self._num_executions
        assert 0 <= dpu_id < self._num_dpus

        bytes_: List[Byte] = []

        start_elem = self._input_size_dpu_8bytes * dpu_id
        twiddle_start_elem = self._twiddle_per_dpu * dpu_id

        for b in range(self._batch_size[dpu_id]):
            for i in range(self._input_size_dpu_8bytes):
                element_immediate = Immediate(Representation.UNSIGNED, 32, self._buffer_a[start_elem + i])
                bytes_ += element_immediate.to_bytes()

        for i in range(self._twiddle_per_dpu):
            element_immediate = Immediate(Representation.UNSIGNED, 32, self._buffer_b[twiddle_start_elem + i])
            bytes_ += element_immediate.to_bytes()

        return Bin(bytes_)

    def output_dpu_mram_heap_pointer_name(self, execution: int, dpu_id: int) -> Optional[Bin]:
        assert 0 <= execution < self._num_executions
        assert 0 <= dpu_id < self._num_dpus

        bytes_: List[Byte] = []

        start_elem = self._input_size_dpu_8bytes * dpu_id

        for b in range(self._batch_size[dpu_id]):
            for i in range(self._input_size_dpu_8bytes):
                element_immediate = Immediate(Representation.SIGNED, 32, self._buffer_c[start_elem + i])
                bytes_ += element_immediate.to_bytes()

        return Bin(bytes_)

    def dpu_input_arguments(self, execution: int, dpu_id: int) -> Optional[Bin]:
        assert 0 <= execution < self._num_executions
        assert 0 <= dpu_id < self._num_dpus

        bytes_: List[Byte] = []

        # input array
        size_immediate = Immediate(Representation.UNSIGNED, 32, self._size[dpu_id])
        bytes_ += size_immediate.to_bytes()

        # twiddle factors
        transfer_size_immediate = Immediate(Representation.UNSIGNED, 32, self._transfer_size[dpu_id])
        bytes_ += transfer_size_immediate.to_bytes()

        kernel_immediate = Immediate(Representation.UNSIGNED, 32, self._kernel[dpu_id])
        bytes_ += kernel_immediate.to_bytes()
        
        size_immediate = Immediate(Representation.UNSIGNED, 32, self._batch_size[dpu_id])
        bytes_ += size_immediate.to_bytes()

        return Bin(bytes_)

    def dpu_results(self, execution: int, dpu_id: int) -> Optional[Bin]:
        assert 0 <= execution < self._num_executions
        assert 0 <= dpu_id < self._num_dpus

        return None

