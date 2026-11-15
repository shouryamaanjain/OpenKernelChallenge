__global__ void k(int n){
  switch(n){
#define C(i) case i: asm volatile("cp.async.wait_group " #i ";" ::: "memory"); break;
  C(0) C(7) C(8) C(15) C(20) C(31) C(63)
  }
}
