cmake_minimum_required(VERSION 3.16)

include_directories(.) # find all .h files in the current directory

file(GLOB_RECURSE SRCS *.cc) 
# file(): 파일시스템과 관련된 작업을 수행하는 함수
# GLOB_RECURSE: 지정된 패턴에 맞는 파일들을 재귀적으로 검색하여 변수에 저장
# SRCS: 검색된 파ㅣ일들의 경로 목록을 저장하는 변수 이름
# .cc확장자로 끝나는 모든 파일 

add_executable(uPIMulator ${SRCS})
