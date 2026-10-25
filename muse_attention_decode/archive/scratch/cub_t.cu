#include <cub/block/block_radix_sort.cuh>
__global__ void k(int* d) {
  using BRS = cub::BlockRadixSort<int, 256, 4>;
  __shared__ typename BRS::TempStorage tmp;
  int keys[4];
  for (int i = 0; i < 4; i++) keys[i] = d[threadIdx.x * 4 + i];
  BRS(tmp).Sort(keys);
  for (int i = 0; i < 4; i++) d[threadIdx.x * 4 + i] = keys[i];
}
int main() { return 0; }
