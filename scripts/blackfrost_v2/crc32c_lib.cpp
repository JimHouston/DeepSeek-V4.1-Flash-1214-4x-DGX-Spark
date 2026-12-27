#include <cstdint>
#include <cstddef>
#include <arm_acle.h>
#include <cstring>

extern "C" uint32_t dsw_crc32c(const uint8_t* p, size_t n, uint32_t crc) {
  crc = ~crc;
  while (n && (reinterpret_cast<uintptr_t>(p) & 7)) {
    crc = __crc32cb(crc, *p++);
    n--;
  }
  while (n >= 32) {
    uint64_t v[4];
    std::memcpy(v, p, 32);
    crc = __crc32cd(crc, v[0]);
    crc = __crc32cd(crc, v[1]);
    crc = __crc32cd(crc, v[2]);
    crc = __crc32cd(crc, v[3]);
    p += 32;
    n -= 32;
  }
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    n -= 8;
  }
  while (n--) crc = __crc32cb(crc, *p++);
  return ~crc;
}
