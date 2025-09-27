#ifndef LINEAR_REGRESSION_H_
#define LINEAR_REGRESSION_H_

#include "matrix.h"
#include <cstddef>
#include <string>
#include <vector>
#include <iostream>
#include "random.h"

namespace dc = djaycocoret;

namespace djayco_learn {
    class Linear_regression {
        private:
            std::string name;
            double alpha;
            int max_iterations;
            int dimensions;
        protected:
            dc::Matrix weight;
            bool trained;
        public:
            Linear_regression(double alpha, int max_iterations, int dimensions)
                :name("Linear regression"), alpha(alpha), trained(false), max_iterations(max_iterations)
            , dimensions(dimensions + 1) {
                    this->init_params(dimensions + 1);
                }

            std::string return_string() const;

            void init_params(int dimensions);


            virtual dc::Matrix predict(const dc::Matrix& x) const {
                if (!trained) {
                    std::cout << "Linear regression has not been fitted yet." << std::endl;
                }
                dc::Matrix x_with_bias;
                if (x.get_columns() < this->weight.get_rows()) {
                    x_with_bias = add_bias_column(x);
                } else {
                    x_with_bias = x;
                }

                dc::Matrix y_pred = x_with_bias * weight;
                return y_pred;
            }

            dc::Matrix add_bias_column(const dc::Matrix& x) const;

            void fit(const dc::Matrix& x, const dc::Matrix& y, int iterations);

            dc::Matrix calc_grad_weights(const dc::Matrix& x, const dc::Matrix& y) const;

            double get_alpha() const;

            void set_alpha(double new_alpha);

            void print_params() const;

    };





    inline std::string Linear_regression::return_string() const {
        return name + " " + std::to_string(trained);
    }

    inline dc::Matrix Linear_regression::add_bias_column(const dc::Matrix& x) const {
        std::vector<std::vector<double>> x_with_bias;
        x_with_bias.reserve(x.get_rows());

        for (size_t i = 0; i < x.get_rows(); i++) {
            std::vector<double> row;
            row.reserve(static_cast<int>(x.get_columns()) + 1);
            row.push_back(1.0);

            for (size_t j = 0; j < x.get_columns(); j++) {
                row.push_back(x(i, j));
            }
            x_with_bias.push_back(row);
        }

        return dc::Matrix(x_with_bias);
    }

    inline void Linear_regression::fit(const dc::Matrix& x, const dc::Matrix& y, int iterations) {
        dc::Matrix x_with_bias = add_bias_column(x);

        for (int i = 0; i < iterations; i++) {
            weight = weight - this->calc_grad_weights(x_with_bias, y) * alpha;
        }
        trained = true;
    }


    inline dc::Matrix Linear_regression::calc_grad_weights(const dc::Matrix& x_with_bias, const dc::Matrix& y) const {
        dc::Matrix grad = x_with_bias.transpose() * ((x_with_bias * weight) - y) / x_with_bias.get_rows();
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
        weight.print_matrix();
    }

    inline void Linear_regression::init_params(int dimensions) {
        std::vector<double> temp_values;
        temp_values.reserve(dimensions);

        for (int i = 0; i < dimensions; i++) {
            temp_values.push_back(randomDouble(-1, 1));
        }

        this->weight = dc::Matrix(temp_values);
    }

}

#endif // end LINEAR_REGRESSION_H_
