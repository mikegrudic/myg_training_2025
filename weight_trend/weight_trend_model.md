# weight_trend.py: the models

Weigh-ins $y_k$ at times $t_k$ (days, sorted, irregular), $k = 0 \dots N-1$, in the plot's unit (lb or kg).

## 1. Level: a Kalman filter

### Model

A weigh-in is the underlying weight (the *level*, the quantity wanted) plus a short-lived deviation (*water*: fluid,
glycogen, gut contents) plus independent noise (scale and timing):

$$
y_k = L(t_k) + u(t_k) + \varepsilon_k, \qquad \varepsilon_k \sim \mathcal N(0, r).
$$

The level is a random walk and the water an Ornstein–Uhlenbeck process, driven by independent Wiener processes:

$$
dL = \sqrt{q}\, dW_1, \qquad du = -\frac{u}{\tau}\, dt + \sqrt{\frac{2v}{\tau}}\, dW_2.
$$

So $L$ gains variance $q$ per day, and $u$ has stationary variance $v$ and autocorrelation $e^{-|\Delta t|/\tau}$.
Four parameters: $\theta = (q, r, v, \tau)$.

### Exact discretization

With state $x_k = (L_k, u_k)^\top$, $\Delta_k = t_k - t_{k-1}$ and $\phi_k = e^{-\Delta_k/\tau}$:

$$
x_k = F_k x_{k-1} + w_k, \quad
F_k = \begin{pmatrix} 1 & 0 \\ 0 & \phi_k \end{pmatrix}, \quad
w_k \sim \mathcal N(0, Q_k), \quad
Q_k = \begin{pmatrix} q\Delta_k & 0 \\ 0 & v(1-\phi_k^2) \end{pmatrix},
$$

$$
y_k = H x_k + \varepsilon_k, \qquad H = (1 \;\; 1).
$$

Any $\Delta_k \ge 0$ works; simultaneous weigh-ins differ only by $\varepsilon$.

#### Derivation

Integrate each SDE from $t_{k-1}$ to $t_k$.

*Level.* $dL = \sqrt q\, dW_1$ integrates directly:

$$
L_k = L_{k-1} + \sqrt q \left[ W_1(t_k) - W_1(t_{k-1}) \right],
$$

and a Wiener increment over $\Delta_k$ is $\mathcal N(0, \Delta_k)$, so the step is $\mathcal N(0, q\Delta_k)$.

*Water.* Multiply $du + (u/\tau)\,dt = \sqrt{2v/\tau}\, dW_2$ by the integrating factor $e^{t/\tau}$:

$$
d\!\left(e^{t/\tau} u\right) = e^{t/\tau} \sqrt{2v/\tau}\; dW_2 .
$$

Integrate and multiply by $e^{-t_k/\tau}$:

$$
u_k = \phi_k\, u_{k-1} + \xi_k, \qquad
\xi_k = \sqrt{\frac{2v}{\tau}} \int_{t_{k-1}}^{t_k} e^{-(t_k - s)/\tau}\, dW_2(s).
$$

$\xi_k$ is a Wiener integral of a deterministic function, so it is Gaussian with mean zero and, by the Itô isometry,

$$
\mathrm{Var}\,\xi_k = \frac{2v}{\tau} \int_{t_{k-1}}^{t_k} e^{-2(t_k - s)/\tau}\, ds
= \frac{2v}{\tau}\cdot\frac{\tau}{2}\left(1 - e^{-2\Delta_k/\tau}\right) = v\,(1 - \phi_k^2).
$$

Check: if $\mathrm{Var}\,u_{k-1} = v$, then $\mathrm{Var}\,u_k = \phi_k^2 v + v(1-\phi_k^2) = v$; the stationary variance
holds at any spacing.

*Why this is exact.*
- $W_1$ and $W_2$ are independent, so $Q_k$ is diagonal.
- Increments over disjoint intervals are independent, so the $w_k$ are independent across $k$, and $x_k$ is a Gaussian
  Markov chain.
- Its joint distribution at the weigh-in times is the continuous model's, whatever the $\Delta_k$. Nothing has been
  linearized or assumed small.

An Euler step, $u_k = (1 - \Delta_k/\tau)\, u_{k-1} + \mathcal N(0, 2v\Delta_k/\tau)$, agrees only for
$\Delta_k \ll \tau$. Here $\tau \approx 2$ days, weigh-ins are a day or more apart, and the history has gaps of weeks.
There an Euler step flips the sign of $u$ ($1 - \Delta/\tau < 0$) and inflates its variance without bound, where the
exact step forgets the water ($\phi \to 0$) and resets its variance to $v$.

The noise $\varepsilon_k$ exists only at the weigh-ins, so it needs no discretization.

### Recursion

Predict:
$$
\hat x_{k|k-1} = F_k \hat x_{k-1}, \qquad P_{k|k-1} = F_k P_{k-1} F_k^\top + Q_k.
$$

Update:
$$
e_k = y_k - H \hat x_{k|k-1}, \quad S_k = H P_{k|k-1} H^\top + r, \quad K_k = P_{k|k-1} H^\top / S_k,
$$
$$
\hat x_k = \hat x_{k|k-1} + K_k e_k, \qquad P_k = P_{k|k-1} - K_k H P_{k|k-1}.
$$

Start, before the first weigh-in: $\hat x_{0|-1} = (y_0, 0)^\top$, $P_{0|-1} = \mathrm{diag}(10^4, v)$. The level is
diffuse ($10^4 \gg v + r$) and the water at its stationary variance, so $e_0 = 0$ and the first update leaves
$\hat L_0 = y_0$ with variance $\approx v + r$.

### Fitting $\theta$

Maximum likelihood from the one-step prediction errors:

$$
\ln \mathcal L(\theta) = -\frac12 \sum_{k \ge 1} \left[ \ln(2\pi S_k) + \frac{e_k^2}{S_k} \right]
$$

($k = 0$ dropped: the diffuse start). Maximized over $\ln\theta$ by Nelder–Mead, best of three starts scaled to the
data, on every weigh-in up to the window's end, not only the window's.

### What the script reports

The level at time $t$ given the weigh-ins up to it, $k$ the last of them:

$$
\hat L(t) = \hat L_k, \qquad \sigma_L^2(t) = P_{LL,k} + q\,(t - t_k).
$$

This is the filtered (causal) estimate, what was knowable that day given $\hat\theta$; it steps at each weigh-in. Its
band is $\pm\sigma_L$. The water, likewise, with $\phi = e^{-(t - t_k)/\tau}$:

$$
\hat u(t) = \phi\,\hat u_k, \qquad \sigma_u^2(t) = \phi^2 P_{uu,k} + (1 - \phi^2)\,v,
$$

drawn under the weight plot with the weigh-ins less the filtered level, $y_k - \hat L_k$.

Forecast $h$ days past the window's end $T$ (the later of the end of its last day and its last weigh-in; the window
is in local dates, as for the quadratic). With $k$ the last weigh-in up to $T$ and $\phi = e^{-(T+h-t_k)/\tau}$, the
level has

$$
\text{mean } \hat L_k, \qquad \sigma_{\text{level}}^2 = \sigma_L^2(T) + qh,
$$

and a single weigh-in

$$
\text{mean } \hat L_k + \phi\,\hat u_k, \qquad
\sigma_{\text{one weigh-in}}^2 = \sigma_{\text{level}}^2 + 2\phi P_{Lu,k} + \phi^2 P_{uu,k} + (1-\phi^2)\,v + r,
$$

both exact under the model. The $\phi$ terms matter only for $h \lesssim 2\tau$.

### Check: past forecasts

Every 7 days from day 30 of the history, at $t_e$, each weigh-in $j$ after $t_e$ and within 3 days of $t_e + h$ is
forecast as a single weigh-in from the weigh-ins up to $t_e$ (the formulas above with $T + h \to t_j$). The panel gives
the RMS of the errors, the RMS of the errors over their $\sigma_j$ (1 if the model's errors are right), and the numbers
of weigh-ins and forecast dates. Two caveats: $\theta$ is fitted on all the data, so these are not strictly out of
sample; and errors that share a forecast date or overlap in horizon are correlated, so the second RMS is less certain
than the count suggests. Simulating the fitted model at the real weigh-in times (300 datasets, $\theta$ known), it is
$0.99 \pm 0.11$ at $h = 30$ and $1.00 \pm 0.05$ at $h = 1$ and 3.

## 2. Quadratic trend over the window

For the weigh-ins in the window, with $s = (t - t_0)/7$ in weeks from the window's midpoint $t_0$:

$$
y_i = a + b s_i + c s_i^2 + e_i, \qquad e_i \sim \mathcal N(0, \sigma^2).
$$

With one unknown $\sigma$ for all weigh-ins, maximum likelihood for $\beta = (a,b,c)$ is least squares:
$\hat\beta = (X^\top X)^{-1} X^\top y$, with rows $X_i = (1, s_i, s_i^2)$. Then, for $n$ weigh-ins,

$$
\hat\sigma^2 = \frac{\mathrm{RSS}}{n-3}, \qquad \mathrm{Cov}(\hat\beta) = \hat\sigma^2 (X^\top X)^{-1}, \qquad
\mathrm{sd}(\hat\sigma) \approx \frac{\hat\sigma}{\sqrt{2(n-3)}}
$$

($\hat\sigma^2$ is the unbiased estimate, not the maximum-likelihood $\mathrm{RSS}/n$).

Rate at the window's end $s_T$: $b + 2 c s_T$ per week, with variance $g^\top \mathrm{Cov}(\hat\beta)\, g$,
$g = (0, 1, 2 s_T)^\top$.

These errors assume independent $e_i$. Under the level model they are not (water persists about $\tau$ days and the
level wanders), so the errors are too small. The panel says so.

## 3. Assumptions and limits

- Gaussian throughout; $\theta$ constant over the whole history (since Aug 2024).
- Anything lasting much longer than $\tau$ (a week of glycogen loading, a month on a diet) counts as level.
- Time of day, clothing and meals are not modeled; they fall in $\varepsilon$ and $u$.
- $\sigma_L$ does not include the uncertainty of $\hat\theta$.
- No trend in the level: the random walk has no drift or momentum. Backtests found none worth having (Section 4).

## 4. Results, 2026-12-28 (405 weigh-ins since Aug 2024)

| | Value |
|---|---|
| Level random walk $\sqrt{30q}$ | 1.7 lb in 30 days |
| Water $\sqrt v$, $\tau$ | 1.2 lb, 2.0 days |
| Noise $\sqrt r$ | 1.0 lb |
| Error of the level on Dec 28 | ± 0.9 lb |
| Error of the 30-day forecast | ± 1.9 level, ± 2.4 one weigh-in |
| Past 30-day forecasts | RMS error 2.8 lb; error/$\sigma$ RMS 1.06 (329 weigh-ins, 89 forecast dates) |

Validation:

- **Without water** (level + white noise only): AIC worse by 13.
- **One-step errors** $e_k/\sqrt{S_k}$: sd 0.98, 70 % within ±1 (Gaussian: 68 %).
- **Simulation** of 100 datasets from the fitted $\theta$ at the real weigh-in times, refitted ($q$ in lb²/day, $r$ and
  $v$ in lb², $\tau$ in days):
  - $q$ is recovered without bias (median 0.095, truth 0.095).
  - $r$, $v$ and $\tau$ trade off: medians 0.93, 1.49 and 1.9 against truths 1.02, 1.34 and 2.0, with $\tau$'s 68 %
    range 1.2–3.4 days.
  - The filtered level is within $\pm\sigma_L$ of the truth 67.6 % of the time (Gaussian: 68.3 %).
- **Forecast backtests:** no trend forecast (quadratic, linear or exponentially weighted) beat a recent mean at 3–30
  days.
