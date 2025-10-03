#ifndef KNN_CLASSIFIER_
#define KNN_CLASSIFIER_
#include <Eigen/Dense>
#include "list.h"
#include <cmath>

namespace djayco_learn {
    class KNN_classifier {
        private:
            int k;
            bool trained;
            Eigen::MatrixXd X;
            Eigen::VectorXd y;

        public:
            KNN_classifier(int k) : k(k), trained(false) {}

            void set_k(int k) {
                this->k = k;
            }

            int get_k() const {
                return this->k;
            }

            void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) {
                this->X = X;
                this->y = y;
                this->trained = true;
            }

            Eigen::VectorXd predict(const Eigen::MatrixXd& X_test) {
                if (!trained) {
                    throw std::runtime_error("Model must be trained before prediction");
                }

                Eigen::VectorXd pred(X_test.rows());

                for (int i = 0; i < X_test.rows(); i++) {
                    djayco_util::Node start(0.0, false);
                    for (int j = 0; j < this->X.rows(); j++) {
                        double distance = 0.0;
                        for (int col = 0; col < this->X.cols(); col++) {
                            double diff = X_test(i, col) - this->X(j, col);
                            distance += diff * diff;
                        }
                        distance = sqrt(distance);
                        djayco_util::Node* node = new djayco_util::Node(distance, this->y(j));
                        start.insert(node);
                    }
                    pred(i) = start.classify(this->k);
                    djayco_util::Node* current = start.next;
                    while (current != nullptr) {
                        djayco_util::Node* temp = current;
                        current = current->next;
                        delete temp;
                    }
                }
                return pred;
            }
    };
}
#endif
