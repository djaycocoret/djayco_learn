#include "../logistic-regression.h"
#include <iostream>
#include <iomanip>
#include <Eigen/Dense>

int main() {
    std::cout << "Logistic Regression: Binary Classification Test" << std::endl;
    std::cout << "Problem: Predict Pass/Fail based on study hours and attendance" << std::endl;
    std::cout << "Features: [study_hours, attendance_rate] -> Pass(1) or Fail(0)" << std::endl << std::endl;

    // Create a linearly separable dataset
    // Decision boundary: roughly study_hours + 2*attendance > 1.5
    Eigen::MatrixXd X(20, 2);
    Eigen::VectorXd y(20);

    // Training data: [study_hours, attendance_rate]
    X << // Pass cases (y=1): high study OR high attendance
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

    y << 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  // First 10: Pass
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0;  // Last 10: Fail

    // Display training data
    std::cout << "Training Data:" << std::endl;
    std::cout << "Study Hours | Attendance | Actual | Expected" << std::endl;
    std::cout << "------------|------------|--------|----------" << std::endl;
    for (int i = 0; i < 20; i++) {
        std::cout << std::setw(11) << std::fixed << std::setprecision(1) << X(i,0)
                  << " | " << std::setw(10) << X(i,1)
                  << " | " << std::setw(6) << y(i)
                  << " | " << (X(i,0) + 2*X(i,1) > 1.5 ? "Pass" : "Fail") << std::endl;
    }
    std::cout << std::endl;

    // Train logistic regression
    djayco_learn::Logistic_regression model(0.1, 5000, 2);  // learning_rate, max_iter, dimensions

    std::cout << "Training model with 10,000 iterations..." << std::endl;
    model.fit(X, y, 10000);

    std::cout << "\nLearned parameters:" << std::endl;
    model.print_params();

    // Test on training data to see if it learned perfectly
    std::cout << "\nPredictions on training set:" << std::endl;
    Eigen::MatrixXd predictions = model.predict(X);

    std::cout << "Study Hours | Attendance | Actual | Predicted | Binary Pred" << std::endl;
    std::cout << "------------|------------|--------|-----------|------------" << std::endl;

    int correct = 0;
    for (int i = 0; i < 20; i++) {
        double pred_prob = predictions(i, 0);
        int binary_pred = pred_prob > 0.5 ? 1 : 0;
        bool is_correct = binary_pred == y(i);
        if (is_correct) correct++;

        std::cout << std::setw(11) << std::fixed << std::setprecision(1) << X(i,0)
                  << " | " << std::setw(10) << X(i,1)
                  << " | " << std::setw(6) << (int)y(i)
                  << " | " << std::setw(9) << std::setprecision(3) << pred_prob
                  << " | " << std::setw(10) << binary_pred
                  << (is_correct ? " ✓" : " ✗") << std::endl;
    }

    std::cout << "\nTraining Accuracy: " << correct << "/20 ("
              << std::fixed << std::setprecision(1) << (100.0 * correct / 20) << "%)" << std::endl;

    if (correct == 20) {
        std::cout << "🎉 Perfect! The model learned the training set completely." << std::endl;
    } else {
        std::cout << "The model hasn't fully learned the training set. Try:" << std::endl;
        std::cout << "- More iterations" << std::endl;
        std::cout << "- Different learning rate" << std::endl;
        std::cout << "- Check if data is linearly separable" << std::endl;
    }

    return 0;
}
