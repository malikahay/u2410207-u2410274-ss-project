| case | N | max err vs numpy FFT | matrix vs loop | IDFT round-trip | Parseval | pass |
|---|---|---|---|---|---|---|
| impulse N=8 | 8 | 0.0e+00 | 0.0e+00 | 4.7e-16 | 0.0e+00 | ✅ |
| DC N=8 | 8 | 4.7e-16 | 0.0e+00 | 1.1e-15 | 0.0e+00 | ✅ |
| on-bin cosine k=3 N=8 | 8 | 7.3e-16 | 2.2e-16 | 1.1e-15 | 6.7e-16 | ✅ |
| off-bin cosine k=3.5 N=8 | 8 | 1.2e-15 | 6.7e-17 | 1.2e-15 | 6.7e-16 | ✅ |
| random real N=8 | 8 | 1.3e-15 | 3.9e-17 | 9.1e-16 | 0.0e+00 | ✅ |
| random complex N=8 | 8 | 6.1e-16 | 1.2e-16 | 1.1e-15 | 0.0e+00 | ✅ |
| impulse N=16 | 16 | 0.0e+00 | 0.0e+00 | 1.1e-15 | 0.0e+00 | ✅ |
| DC N=16 | 16 | 1.8e-15 | 9.1e-16 | 3.8e-15 | 0.0e+00 | ✅ |
| on-bin cosine k=3 N=16 | 16 | 2.2e-15 | 3.3e-15 | 4.8e-15 | 0.0e+00 | ✅ |
| off-bin cosine k=3.5 N=16 | 16 | 3.3e-15 | 5.0e-15 | 4.9e-15 | 4.4e-16 | ✅ |
| random real N=16 | 16 | 4.8e-15 | 8.1e-15 | 4.6e-15 | 8.5e-16 | ✅ |
| random complex N=16 | 16 | 3.6e-15 | 3.5e-15 | 8.8e-15 | 1.1e-15 | ✅ |
| impulse N=64 | 64 | 0.0e+00 | 0.0e+00 | 2.5e-15 | 0.0e+00 | ✅ |
| DC N=64 | 64 | 2.5e-15 | 3.5e-15 | 1.3e-14 | 0.0e+00 | ✅ |
| on-bin cosine k=3 N=64 | 64 | 6.5e-15 | 4.5e-15 | 1.6e-14 | 1.1e-15 | ✅ |
| off-bin cosine k=3.5 N=64 | 64 | 2.7e-14 | 1.8e-14 | 1.9e-14 | 7.3e-15 | ✅ |
| random real N=64 | 64 | 2.9e-14 | 1.6e-14 | 2.4e-14 | 6.1e-16 | ✅ |
| random complex N=64 | 64 | 1.4e-14 | 1.6e-14 | 3.1e-14 | 1.1e-15 | ✅ |
| random real N=100 | 100 | 2.5e-14 | 2.8e-14 | 6.6e-14 | 1.1e-15 | ✅ |

| analytic property | pass |
|---|---|
| impulse -> flat spectrum of ones | ✅ |
| DC -> X[0]=N, others 0 | ✅ |
| cos(k=3) -> N/2 at bins 3 and N-3 | ✅ |
| sin(k=3) -> phase -90 deg at bin 3 | ✅ |
| cos(k=3, +45 deg) -> phase +45 deg at bin 3 | ✅ |
| circular shift theorem | ✅ |
| real input -> X[N-m] = conj(X[m]) | ✅ |
