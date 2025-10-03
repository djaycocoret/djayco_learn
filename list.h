#ifndef LIST_H_
#define LIST_H_
#include <stdexcept>

namespace djayco_util {
    class Node {
    public:
        double distance;
        bool y;
        Node* next;

        Node(double distance, bool y) : distance(distance), y(y), next(nullptr) {}

        void insert(Node* ptr) {
            if (next == nullptr || ptr->distance < next->distance) {
                ptr->next = next;
                next = ptr;
            } else {
                next->insert(ptr);
            }
        }

        bool classify(int k) {
            if (k <= 0) {
                throw std::invalid_argument("k must be positive");
            }
            int true_count = 0;
            int total_count = 0;
            Node* current = this->next;
            while (current != nullptr && total_count < k) {
                if (current->y == true) {
                    true_count++;
                }
                current = current->next;
                total_count++;
            }

            if (total_count == 0) {
                throw std::runtime_error("No neighbors found for classification");
            }
            return true_count > (total_count / 2);
        }
    };
}
#endif
