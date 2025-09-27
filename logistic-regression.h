#include "linear-regression.h"

using namespace djayco_learn;

class Logistic_regression : public Linear_regression {
    public:
        Logistic_regression(double alpha, int max_iterations, int dimensions)
            : Linear_regression(alpha, max_iterations, dimensions) {}

        dc::Matrix predict(const dc::Matrix& x) const override {
            if (!trained) {
                std::cout << "Logistic regression has not been fitted yet." << std::endl;
            }

            dc::Matrix x_with_bias;
            if (x.get_columns() < this->weight.get_rows()) {
                x_with_bias = add_bias_column(x);
            } else {
                x_with_bias = x;
            }

            dc::Matrix y_pred = x_with_bias * weight;

            dc::Matrix neg_y_pred = y_pred * -1.0;
            dc::Matrix exp_neg = neg_y_pred.elementwise_exp();
            dc::Matrix one_plus_exp = exp_neg + 1.0;
            dc::Matrix ret = one_plus_exp.elementwise_inverse();

            return ret;
        }
    };
