| task | metric | model | mean ± std | seeds |
|---|---|---|---|---|
| henon | nrmse | Echo state network | 0.0037 ± 0.0003 | 5 |
| henon | nrmse | Linear AR (10 lags) | 0.8535 ± 0.0000 | 5 |
| henon | nrmse | LSTM | 0.0203 ± 0.0084 | 5 |
| henon | nrmse | No reservoir (control) | 0.2796 ± 0.0000 | 5 |
| henon | nrmse | Spiking reservoir (pulse) | 0.5864 ± 0.0070 | 5 |
| henon | nrmse | Spiking reservoir (DC) | 0.2988 ± 0.0242 | 5 |
| henon | nrmse | Spiking + STDP (pulse) | 0.6639 ± 0.0178 | 5 |
| mackey_glass | nrmse | Echo state network | 0.0021 ± 0.0002 | 5 |
| mackey_glass | nrmse | Linear AR (10 lags) | 0.1077 ± 0.0000 | 5 |
| mackey_glass | nrmse | LSTM | 0.0274 ± 0.0176 | 5 |
| mackey_glass | nrmse | No reservoir (control) | 0.4186 ± 0.0000 | 5 |
| mackey_glass | nrmse | Spiking reservoir (pulse) | 0.3712 ± 0.0137 | 5 |
| mackey_glass | nrmse | Spiking reservoir (DC) | 0.3205 ± 0.0130 | 5 |
| mackey_glass | nrmse | Spiking + STDP (pulse) | 0.3760 ± 0.0145 | 5 |
| memory | memory_capacity | Echo state network | 10.1370 ± 0.6307 | 5 |
| memory | memory_capacity | Spiking reservoir (pulse) | 0.5663 ± 0.0941 | 5 |
| narma10 | nrmse | Echo state network | 0.4701 ± 0.0298 | 5 |
| narma10 | nrmse | Linear AR (10 lags) | 0.5921 ± 0.0224 | 5 |
| narma10 | nrmse | LSTM | 0.2346 ± 0.0318 | 5 |
| narma10 | nrmse | No reservoir (control) | 0.8793 ± 0.0127 | 5 |
| narma10 | nrmse | Spiking reservoir (pulse) | 0.8778 ± 0.0197 | 5 |
| narma10 | nrmse | Spiking reservoir (DC) | 0.8742 ± 0.0107 | 5 |
| narma10 | nrmse | Spiking + STDP (pulse) | 0.8649 ± 0.0097 | 5 |
| vowels | accuracy | Echo state network | 0.9811 ± 0.0019 | 5 |
| vowels | accuracy | LogReg, mean+std | 0.9611 ± 0.0024 | 5 |
| vowels | accuracy | LogReg, resampled | 0.9914 ± 0.0012 | 5 |
| vowels | accuracy | LSTM | 0.9768 ± 0.0041 | 5 |
| vowels | accuracy | No reservoir (control) | 0.9854 ± 0.0024 | 5 |
| vowels | accuracy | No reservoir, noisy pulses | 0.9757 ± 0.0083 | 5 |
| vowels | accuracy | Spiking reservoir (pulse) | 0.9654 ± 0.0059 | 5 |
| vowels | accuracy | Spiking reservoir (DC) | 0.9735 ± 0.0132 | 5 |
| vowels | accuracy | Spiking + STDP (pulse) | 0.9697 ± 0.0088 | 5 |
