import numpy as np
import math


Q = 8650753

def butterfly(p, q, w):
    p_long = np.int64(p)
    q_long = np.int64(q)
    w_long = np.int64(w)
    
    q_w_mod = (q_long * w_long) % Q
    
    result_p = (p_long + q_w_mod) % Q
    
    # (p - q_w_mod)가 음수가 될 경우를 대비해 Q를 더해줌
    result_q = (p_long - q_w_mod + Q) % Q
    
    return np.int32(result_p), np.int32(result_q)

def NTT(input_data):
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
        for i in range(BUFFER_SIZE // 2):
            
            # 사용자의 요청에 따라 트위들 팩터를 psi[0]으로 고정
            w = 95
            
            # C 코드의 인덱싱 로직 (DIT 인덱싱)
            index = (i // stage) * (2 * stage) + (i % stage)
            top = index
            bottom = index + stage
            
            # C 코드의 버터플라이 연산
            p = read_cache[top]
            q = read_cache[bottom]
                         
            result_p, result_q = butterfly(p, q, w)
            # print(f"stage: {stage}, idx: {(top, bottom)} top: {p}, bottom: {q}, twiddle: {w} result_p: {result_p}, result_q: {result_q}")
            # C 코드와 동일하게 "in-place" (원본 배열)에 덮어씁니다.
            read_cache[top] = result_p
            read_cache[bottom] = result_q
                
        # 다음 스테이지로
        stage = stage << 1

    return read_cache


input_size = 128
input_array = np.array(range(1, input_size + 1), dtype=np.int32)

result = NTT(input_array)
for i in range(0, len(input_array)):
    print(result[i])

