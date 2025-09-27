#ifndef LOGISTIC_REGRESSION_H_
#define LOGISTIC_REGRESSION_H_

#include "linear-regression.h"

namespace djayco_learn {
    class Logistic_regression : public Linear_regression {
        public:
            Logistic_regression(double alpha, int max_iterations, int dimensions)
                : Linear_regression(alpha, max_iterations, dimensions) {
                    this->name = "Logistic regression";
                    this->trained = false;
                    this->weight = Eigen::VectorXd::Zero(this->dimensions) * 0.01;
                }

                Eigen::MatrixXd predict(const Eigen::MatrixXd& x) const override {
                    if (!trained) {
                        std::cout << "Logistic regression has not been fitted yet." << std::endl;
                    }

                    // Add bias if needed
                    const Eigen::MatrixXd x_with_bias = (x.cols() < weight.rows()) ?
                        add_bias_column(x) : x;

                    // Compute sigmoid: 1 / (1 + exp(-x*w))
                    return (1.0 + (-x_with_bias * weight).array().exp()).inverse();
                }

                Eigen::MatrixXd calc_grad_weights(const Eigen::MatrixXd& x_with_bias, const Eigen::VectorXd& y) const override {
                    Eigen::VectorXd predictions = (1.0 + (-x_with_bias * weight).array().exp()).inverse();
                    Eigen::MatrixXd grad = x_with_bias.transpose() * (predictions - y) / static_cast<double>(x_with_bias.rows());
                    return grad;
                }
        };
    }

    #endif
