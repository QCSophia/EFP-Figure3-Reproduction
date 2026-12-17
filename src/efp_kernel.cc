// Shared quartic terms in the d <= 7 hadronic EnergyFlow basis.
// D is the angle matrix, P = D diag(z) D replaces one edge of K4,
// and s = D z is the factor supplied by a pendant vertex.
#include <cstddef>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT void efp_quartic(std::size_t n, const double* z,
        const double* D, const double* P, const double* s, double* out) {
    double plain = 0, doubled = 0, leaf = 0, split = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double* a = D+i*n;
        const double* u = P+i*n;
        for (std::size_t j = i+1; j < n; ++j) {
            const double* b = D+j*n;
            const double* v = P+j*n;
            const double zij = z[i]*z[j];
            for (std::size_t k = j+1; k < n; ++k) {
                const double* c = D+k*n;
                const double* w = P+k*n;
                const double zijk = zij*z[k];
                const double abc = a[j]*a[k]*b[k];
                const double extra = a[j]+a[k]+b[k];
                const double pendant = s[i]+s[j]+s[k];
                // Sum products with one edge replaced; never divide by an angle.
                const double repl = (u[j]*a[k]+a[j]*u[k])*b[k]+a[j]*a[k]*v[k];
                double sum = 0, sum_edge = 0, sum_leaf = 0, sum_repl = 0;
                #pragma omp simd reduction(+:sum,sum_edge,sum_leaf,sum_repl)
                for (std::size_t l = k+1; l < n; ++l) {
                    const double ab = a[l]*b[l];
                    const double term = z[l]*ab*c[l];
                    sum += term;
                    sum_edge += term*(a[l]+b[l]+c[l]);
                    sum_leaf += term*s[l];
                    sum_repl += z[l]*((u[l]*b[l]+a[l]*v[l])*c[l]+ab*w[l]);
                }
                plain += zijk*abc*sum;
                doubled += zijk*abc*(sum_edge+sum*extra);
                leaf += zijk*abc*(sum_leaf+sum*pendant);
                split += zijk*(abc*sum_repl+repl*sum);

                // The two endpoints of a replaced edge may be the SAME index.
                // For each sorted triple, any of its three entries can be repeated.
                split += 0.5*zijk*abc*(z[i]*u[i]*a[j]*a[k]
                                    + z[j]*v[j]*a[j]*b[k]
                                    + z[k]*w[k]*a[k]*b[k]);
            }
        }
    }
    // 4! permutations, 4 per distinguished edge, 6 per distinguished vertex.
    out[0] = 24*plain;
    out[1] = 4*doubled;
    out[2] = 6*leaf;
    out[3] = 4*split;
}
