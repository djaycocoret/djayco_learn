#ifndef LINEAR_REGRESSION_H_
#define LINEAR_REGRESSION_H_

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>
#include <iostream>
#include "random.h"

namespace djayco_learn {
    class Linear_regression {
        private:
            std::string name;
            double alpha;
            int max_iterations;
            int dimensions;
        protected:
            Eigen::VectorXd weight;
            bool trained;
        public:
            Linear_regression(double alpha, int max_iterations, int dimensions)
                :name("Linear regression"), alpha(alpha), trained(false), max_iterations(max_iterations)
            , dimensions(dimensions + 1) {
                    this->init_params(this->dimensions);
                }

            std::string return_string() const;

            void init_params(int dimensions);


            virtual Eigen::MatrixXd predict(const Eigen::MatrixXd& x) const {
                if (!trained) {
                    std::cout << "Linear regression has not been fitted yet." << std::endl;
                }
                Eigen::MatrixXd x_with_bias;
                if (x.cols() < this->weight.rows()) {
                    x_with_bias = add_bias_column(x);
                } else {
                    x_with_bias = x;
                }

                Eigen::MatrixXd y_pred = x_with_bias * weight;
                return y_pred;
            }

            Eigen::MatrixXd add_bias_column(const Eigen::MatrixXd& x) const;

            void fit(const Eigen::MatrixXd& x, const Eigen::VectorXd& y, int iterations);

            Eigen::MatrixXd calc_grad_weights(const Eigen::MatrixXd& x, const Eigen::VectorXd& y) const;

            double get_alpha() const;

            void set_alpha(double new_alpha);

            void print_params() const;

    };





    inline std::string Linear_regression::return_string() const {
        return name + " " + std::to_string(trained);
    }

    inline Eigen::MatrixXd Linear_regression::add_bias_column(const Eigen::MatrixXd& x) const {
        Eigen::MatrixXd x_with_bias(x.rows(), x.cols() + 1);
        x_with_bias.col(0) = Eigen::VectorXd::Ones(x.rows());
        x_with_bias.block(0, 1, x.rows(), x.cols()) = x;
        return x_with_bias;
    }

    inline void Linear_regression::fit(const Eigen::MatrixXd& x, const Eigen::VectorXd& y, int iterations) {
        Eigen::MatrixXd x_with_bias = add_bias_column(x);

        for (int i = 0; i < iterations; i++) {
            weight = weight - this->calc_grad_weights(x_with_bias, y) * alpha;
        }
        trained = true;
    }


    inline Eigen::MatrixXd Linear_regression::calc_grad_weights(const Eigen::MatrixXd& x_with_bias, const Eigen::VectorXd& y) const {
        Eigen::MatrixXd grad = x_with_bias.transpose() * ((x_with_bias * weight) - y) / static_cast<double>(x_with_bias.rows());
        return grad;
    }

    inline double Linear_regression::get_alpha() const {
        return alpha;
    }

    inline void Linear_regression::set_alpha(double new_alpha) {
        alpha = new_alpha;
    }

    inline void Linear_regression::print_params() const {
        std::cout << "Weights (x_0 bias):" << std::endl;
        std::cout << weight.transpose() << std::endl;
    }

    inline void Linear_regression::init_params(int dimensions) {
        this->weight = Eigen::VectorXd::Random(dimensions);
    }

}

#endif // end LINEAR_REGRESSION_H_
