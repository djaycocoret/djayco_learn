#include "linear-regression.h"

using namespace djayco_learn;

namespace djayco_learn {
    class Logistic_regression : public Linear_regression {
        public:
            Logistic_regression(double alpha, int max_iterations, int dimensions)
                : Linear_regression(alpha, max_iterations, dimensions) {}

                Eigen::MatrixXd predict(const Eigen::MatrixXd& x) const override {
                    if (!trained) {
                        std::cout << "Logistic regression has not been fitted yet." << std::endl;
                    }

                    // Add bias if needed
                    const Eigen::MatrixXd& x_with_bias = (x.cols() < weight.rows()) ?
                        add_bias_column(x) : x;

                    // Compute sigmoid: 1 / (1 + exp(-x*w))
                    return (1.0 + (-x_with_bias * weight).array().exp()).inverse();
                }
        };
    }
