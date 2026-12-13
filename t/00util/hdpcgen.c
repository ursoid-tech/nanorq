#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <precode.h>

void hdpc_matrix_print(params *P, u8_vec *HDPC, FILE *stream) {
  u32 m = P->H, n = P->Kprime + P->S;
  fprintf(stream, "HDPC[%ux%u]\n", m, n);
  for (u32 row = 0; row < m; row++) {
    for (u32 col = 0; col < n; col++)
      fprintf(stream, "%02x", uv_E(*HDPC, row, col));
    fprintf(stream, "\n");
  }
  fflush(stream);
}

int main(int argc, char *argv[]) {

  if (argc < 2) {
    fprintf(stderr, "usage: %s <K>\n", argv[0]);
    return -1;
  }

  int K = strtol(argv[1], NULL, 10);
  if (K < 5 || K > 56403) {
    fprintf(stderr, "failed to init codec\n");
    return -1;
  }

  params P = params_init(K);
  u32 n = P.Kprime + P.S, tmp = P.H * n;
  u8 *hdpc_base = (u8 *)malloc(tmp);
  if (!hdpc_base)
    return -1;
  u8_vec HDPC = {.a = hdpc_base, .n = tmp, .m = tmp, .s = n};

  precode_matrix_make_HDPC(&P, &HDPC);
  hdpc_matrix_print(&P, &HDPC, stdout);
  free(hdpc_base);
  return 0;
}
