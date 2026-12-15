#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace GauXC::util {

// Outermost crossing of the absolute-coefficient radial envelope.
template <typename T>
double bounded_shell_cutoff(int32_t l, int32_t nprim, const T* alpha,
                            const T* coeff, double tolerance) {
  if (nprim <= 0 || l < 0 || !std::isfinite(tolerance))
    throw std::domain_error("Invalid shell or screening tolerance");
  for (int i = 0; i < nprim; ++i) {
    if (!(alpha[i] > 0.) || !std::isfinite(alpha[i]))
      throw std::domain_error("Invalid shell exponent");
    if (!std::isfinite(coeff[i]))
      throw std::domain_error("Non-finite realized shell coefficient");
  }
  if (tolerance <= 0.) return std::numeric_limits<double>::infinity();

  std::vector<double> peaks(nprim);
  for (int i = 0; i < nprim; ++i) peaks[i] = std::sqrt(0.5 * l / alpha[i]);

  const auto primitive = [&](int i, double r) -> long double {
    const long double radius = r;
    return std::abs(coeff[i]) * std::pow(radius, l) *
           std::exp(-alpha[i] * radius * radius);
  };
  const auto radial = [&](double r) {
    long double sum = 0.;
    for (int i = 0; i < nprim; ++i) sum += primitive(i, r);
    return sum;
  };

  // Beyond the last primitive peak every term decreases. Start on that tail,
  // using the diffuse primitive's width as a nonzero scale even for s shells.
  double hi = std::sqrt(std::max(1., 0.5 * l)) /
              std::sqrt(*std::min_element(alpha, alpha + nprim));
  while (radial(hi) >= tolerance) hi *= 2.;

  // A contraction can have several peaks, including one between primitive
  // peaks. Visit the outer half first and discard an interval only if an
  // upper bound proves that the entire interval lies below the threshold.
  const auto search = [&](auto& self, double a, double b, long double fa,
                          long double fb) -> double {
    const auto endpoint_max = std::max(fa, fb);
    if (endpoint_max < tolerance) {
      long double upper = 0., weighted_upper = 0.;
      for (int i = 0; i < nprim; ++i) {
        const auto maximum = primitive(i, std::clamp(peaks[i], a, b));
        upper += maximum;
        weighted_upper += alpha[i] * maximum;
      }
      if (upper < tolerance) return -1.;
      // -f_i'' <= 2 alpha_i (2l+1) f_i. The linear-interpolation error
      // bound keeps the search efficient near a tangency of the contraction.
      const auto width = b - a;
      if (endpoint_max + width * width * (2 * l + 1) * weighted_upper / 4 <
          tolerance)
        return -1.;
    } else if (b - a <= 1e-12 * b) {
      return b;  // Conservative edge of a bracket containing the crossing.
    }
    const double m = a + (b - a) * 0.5;
    if (m == a || m == b) return endpoint_max >= tolerance ? b : -1.;
    const auto fm = radial(m);
    const double outer = self(self, m, b, fm, fb);
    return outer >= 0. ? outer : self(self, a, m, fa, fm);
  };
  const double cutoff = search(search, 0., hi, radial(0.), radial(hi));
  if (cutoff < 0.)
    throw std::domain_error("Shell tolerance exceeds the radial function");
  return cutoff;
}

}  // namespace GauXC::util
