#include "../knn-classifier.h"  // Assuming your KNN header file
#include <iostream>
#include <iomanip>
#include <Eigen/Dense>

int main() {
    std::cout << "K-Nearest Neighbors: Binary Classification Test" << std::endl;
    std::cout << "Problem: Predict Pass/Fail based on study hours and attendance" << std::endl;
    std::cout << "Features: [study_hours, attendance_rate] -> Pass(1) or Fail(0)" << std::endl << std::endl;
    
    // Create training dataset - same as logistic regression for comparison
    Eigen::MatrixXd X_train(20, 2);
    Eigen::VectorXd y_train(20);
    
    // Training data: [study_hours, attendance_rate]
    X_train << // Pass cases (y=1): high study OR high attendance
               2.0, 0.9,  // High study, high attendance -> Pass
               1.8, 0.8,  // High study, good attendance -> Pass  
               1.5, 0.9,  // Medium study, high attendance -> Pass
               2.2, 0.7,  // Very high study, good attendance -> Pass
               1.9, 0.8,  // High study, good attendance -> Pass
               1.7, 0.9,  // Good study, high attendance -> Pass
               2.1, 0.6,  // Very high study, medium attendance -> Pass
               1.6, 0.8,  // Good study, good attendance -> Pass
               2.3, 0.5,  // Very high study, low attendance -> Pass (barely)
               1.4, 0.9,  // Medium study, very high attendance -> Pass
               // Fail cases (y=0): low study AND low attendance
               0.5, 0.3,  // Low study, low attendance -> Fail
               0.8, 0.4,  // Low study, low attendance -> Fail
               0.3, 0.5,  // Very low study, medium attendance -> Fail
               0.6, 0.3,  // Low study, low attendance -> Fail
               1.0, 0.2,  // Medium study, very low attendance -> Fail
               0.4, 0.4,  // Low study, low attendance -> Fail
               0.7, 0.3,  // Low study, low attendance -> Fail
               0.2, 0.6,  // Very low study, medium attendance -> Fail
               0.9, 0.3,  // Low-medium study, low attendance -> Fail
               0.5, 0.5;  // Low study, medium attendance -> Fail
    
    y_train << 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  // First 10: Pass
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0;  // Last 10: Fail
    
    // Display training data
    std::cout << "Training Data:" << std::endl;
    std::cout << "Study Hours | Attendance | Label" << std::endl;
    std::cout << "------------|------------|-------" << std::endl;
    for (int i = 0; i < 20; i++) {
        std::cout << std::setw(11) << std::fixed << std::setprecision(1) << X_train(i,0) 
                  << " | " << std::setw(10) << X_train(i,1) 
                  << " | " << (y_train(i) == 1 ? "Pass" : "Fail") << std::endl;
    }
    std::cout << std::endl;
    
    // Test different K values
    std::vector<int> k_values = {1, 3, 5, 7};
    
    for (int k : k_values) {
        std::cout << "=== Testing KNN with K=" << k << " ===" << std::endl;
        
        // Create and fit KNN model
        djayco_learn::KNN_classifier model(k);  // Assuming constructor takes k
        model.fit(X_train, y_train);
        
        // Test on training data (should be perfect for K=1, less perfect for higher K)
        std::cout << "\nPredictions on training set:" << std::endl;
        Eigen::MatrixXd predictions = model.predict(X_train);
        
        std::cout << "Study Hours | Attendance | Actual | Predicted" << std::endl;
        std::cout << "------------|------------|--------|----------" << std::endl;
        
        int correct = 0;
        for (int i = 0; i < 20; i++) {
            int pred_label = static_cast<int>(predictions(i, 0));
            bool is_correct = pred_label == y_train(i);
            if (is_correct) correct++;
            
            std::cout << std::setw(11) << std::fixed << std::setprecision(1) << X_train(i,0) 
                      << " | " << std::setw(10) << X_train(i,1) 
                      << " | " << std::setw(6) << (y_train(i) == 1 ? "Pass" : "Fail")
                      << " | " << std::setw(8) << (pred_label == 1 ? "Pass" : "Fail")
                      << (is_correct ? " ✓" : " ✗") << std::endl;
        }
        
        double accuracy = 100.0 * correct / 20;
        std::cout << "\nTraining Accuracy: " << correct << "/20 (" 
                  << std::fixed << std::setprecision(1) << accuracy << "%)" << std::endl;
        
        if (k == 1) {
            if (correct == 20) {
                std::cout << "✅ Perfect! K=1 should always achieve 100% on training data." << std::endl;
            } else {
                std::cout << "❌ Issue: K=1 should get 100% training accuracy. Check implementation!" << std::endl;
            }
        } else {
            std::cout << "Note: K=" << k << " may not achieve 100% due to neighbor averaging." << std::endl;
        }
        std::cout << std::endl;
    }
    
    // Test some boundary cases
    std::cout << "=== Testing Boundary Cases (K=3) ===" << std::endl;
    djayco_learn::KNN_classifier boundary_model(3);
    boundary_model.fit(X_train, y_train);
    
    // Create test points near the decision boundary
    Eigen::MatrixXd X_boundary(5, 2);
    X_boundary << 1.2, 0.7,  // Boundary case
                  1.0, 0.8,  // Boundary case
                  1.3, 0.6,  // Boundary case
                  0.8, 0.6,  // Boundary case
                  1.1, 0.7;  // Boundary case
    
    std::cout << "Boundary Test Cases:" << std::endl;
    std::cout << "Study Hours | Attendance | Predicted" << std::endl;
    std::cout << "------------|------------|----------" << std::endl;
    
    Eigen::MatrixXd boundary_preds = boundary_model.predict(X_boundary);
    for (int i = 0; i < 5; i++) {
        int pred_label = static_cast<int>(boundary_preds(i, 0));
        std::cout << std::setw(11) << std::fixed << std::setprecision(1) << X_boundary(i,0) 
                  << " | " << std::setw(10) << X_boundary(i,1) 
                  << " | " << std::setw(8) << (pred_label == 1 ? "Pass" : "Fail") << std::endl;
    }
    
    std::cout << "\n🎯 KNN Testing Complete!" << std::endl;
    std::cout << "Expected behavior:" << std::endl;
    std::cout << "- K=1: Should get 100% training accuracy (memorizes training data)" << std::endl;
    std::cout << "- Higher K: May get lower training accuracy due to smoothing effect" << std::endl;
    std::cout << "- Boundary cases: Should show reasonable classification based on nearby points" << std::endl;
    
    return 0;
}
