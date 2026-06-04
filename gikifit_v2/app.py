import os
import sys
import subprocess

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main_menu():
    while True:
        print("\n" + "="*65)
        print("  🏋️  GIKI-FIT NUTRITION OPTIMIZER — MASTER MENU")
        print("="*65)
        print("\n  Which model would you like to run?")
        print("  ----------------------------------")
        print("  [1] Model 1: KNN Pipeline (Primary Recommender)")
        print("  [2] Model 2: Linear Regression (Baseline Macros)")
        print("  [3] Model 3: Random Forest (Best Classifier)")
        print("  [4] Model 4: Decision Tree (Interpretable Rules)")
        print("  [5] Model 5: K-Means Clustering (User Segmentation)")
        print("  [6] 🏆 Compare ALL Models (Accuracy Table)")
        print("\n  [0] Exit")
        print("="*65)
        
        choice = input("\n  Enter your choice (0-6): ").strip()
        
        if choice == '0':
            print("\n  Exiting GIKI-Fit. Goodbye!\n")
            break
            
        elif choice == '1':
            clear_screen()
            subprocess.run([sys.executable, "src/main.py"])
            
        elif choice == '2':
            clear_screen()
            subprocess.run([sys.executable, "src/model_2_linear_regression.py"])
            
        elif choice == '3':
            clear_screen()
            subprocess.run([sys.executable, "src/model_3_random_forest.py"])
            
        elif choice == '4':
            clear_screen()
            subprocess.run([sys.executable, "src/model_4_decision_tree.py"])
            
        elif choice == '5':
            clear_screen()
            subprocess.run([sys.executable, "src/model_5_kmeans.py"])
            
        elif choice == '6':
            clear_screen()
            subprocess.run([sys.executable, "run_all_models.py"])
            
        else:
            print("\n  ❌ Invalid choice. Please enter a number between 0 and 6.")
            
        input("\n  Press Enter to return to the Master Menu...")
        clear_screen()

if __name__ == "__main__":
    clear_screen()
    # Ensure UTF-8 encoding for emojis in Windows terminal
    if sys.platform == "win32":
        os.environ["PYTHONIOENCODING"] = "utf-8"
    main_menu()
