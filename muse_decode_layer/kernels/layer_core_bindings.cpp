
void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);
void ofkr(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);
void cdr_set(int64_t v);
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);
torch::Tensor lts_heur(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);
int64_t lc_edge(int64_t arm);
void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb);
void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
           torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,
           torch::Tensor ids, torch::Tensor ls, torch::Tensor z);
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rfl, int64_t rtarget);
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,
               torch::Tensor s_out, torch::Tensor h_out);
void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb);
void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt,
          int64_t mode, torch::Tensor s0, torch::Tensor a1, torch::Tensor al1, torch::Tensor be1);
