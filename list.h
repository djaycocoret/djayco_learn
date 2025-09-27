#ifndef LIST_H_
#define LIST_H_

namespace djayco_util {
    //change to max heap when appropriate
    class Node {
    public:
        int distance;
        bool y;
        Node* next;

        Node(int distance, bool y) : distance(distance), y(y), next(nullptr) {}

        void insert(Node* ptr) {
            if (next == nullptr || ptr->distance < next->distance) {
                ptr->next = next;
                next = ptr;
            } else {
                next->insert(ptr);
            }
        }

        bool classify(int k) {
            int falses = 0;
            Node* current = this->next;  // Use 'current' instead of 'next'
            for (int i = 0; i < k && current != nullptr; i++) {  // Add null check
                if (current->y == false) {
                    falses++;
                }
                current = current->next;  // Use 'current' instead of 'next'
            }
            return falses <= (k / 2);  // Use <= for proper majority voting
        }


    };


}


#endif
