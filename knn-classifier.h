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

        KNN_classifier(int k) : k(k) {};

        void set_k(int k) {
            this->k = k;
        }

        int get_k() const {
            return this->k;
        }

        void fit(Eigen::MatrixXd& X, Eigen::VectorXd& y) {
            this->X = X;
            this->y = y;
        }

        Eigen::VectorXd predict(Eigen::MatrixXd& X_test) {
            Eigen::VectorXd pred(X_test.rows());

            for (int i = 0; i < X_test.rows(); i++) {
                // Create a priority queue or container to store k nearest neighbors
                djayco_util::Node start(0, false); // Dummy head node

                for (int j = 0; j < this->X.rows(); j++) {
                    double distance = 0;

                    // Calculate Euclidean distance
                    for (int k = 0; k < this->X.cols(); k++) {
                        double diff = X_test(i, k) - this->X(j, k);
                        distance += diff * diff;
                    }

                    distance = sqrt(distance);

                    // Create node and insert it
                    djayco_util::Node* node = new djayco_util::Node(distance, this->y(j));
                    start.insert(node);
                }

                pred(i) = start.classify(this->k);

                // Clean up the linked list after classification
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
