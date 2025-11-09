#!/usr/bin/env python3
"""
Main orchestration script for Bengali ASR Curriculum Learning
Runs all steps in sequence or specific steps as requested
"""

import argparse
import sys
from pathlib import Path
import yaml

def run_step_0():
    """Step 0: Environment Setup"""
    print("\n" + "="*80)
    print("STEP 0: Environment Setup")
    print("="*80)
    from src.setup_environment import main
    main()

def run_step_1_4():
    """Steps 1-4: Data Preparation"""
    print("\n" + "="*80)
    print("STEPS 1-4: Data Preparation, Feature Extraction, Difficulty Scoring, Curriculum Splitting")
    print("="*80)
    from src.data_preparation import main
    main()

def run_step_7():
    """Step 7: Curriculum Training"""
    print("\n" + "="*80)
    print("STEP 7: Curriculum-Based Training")
    print("="*80)
    from src.train_curriculum import main
    main()

def run_step_8():
    """Step 8: Evaluation"""
    print("\n" + "="*80)
    print("STEP 8: Validation and Evaluation")
    print("="*80)
    from src.evaluation import evaluate_all_stages
    import yaml
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    evaluate_all_stages(str(config_path), config['training']['output_dir'])

def run_step_10():
    """Step 10: Model Saving and Deployment"""
    print("\n" + "="*80)
    print("STEP 10: Model Saving and Deployment")
    print("="*80)
    from src.save_model import main
    main()

def run_step_11():
    """Step 11: Analysis and Reporting"""
    print("\n" + "="*80)
    print("STEP 11: Analysis and Reporting")
    print("="*80)
    from src.analysis_reporting import main
    main()

def run_all_steps():
    """Run all steps in sequence"""
    print("\n" + "="*80)
    print("RUNNING ALL STEPS FOR BENGALI ASR CURRICULUM LEARNING")
    print("="*80)
    
    try:
        # Step 0: Environment Setup
        run_step_0()
        
        # Steps 1-4: Data Preparation
        run_step_1_4()
        
        # Step 7: Training (Steps 5-6 are handled within training)
        run_step_7()
        
        # Step 8: Evaluation
        run_step_8()
        
        # Step 10: Model Saving
        run_step_10()
        
        # Step 11: Analysis
        run_step_11()
        
        print("\n" + "="*80)
        print("ALL STEPS COMPLETED SUCCESSFULLY!")
        print("="*80)
        
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(
        description="Bengali ASR Curriculum Learning - Main Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all steps
  python main.py --all

  # Run specific steps
  python main.py --step 0        # Environment setup
  python main.py --step 1-4      # Data preparation
  python main.py --step 7        # Training
  python main.py --step 8        # Evaluation
  python main.py --step 10       # Model Saving
  python main.py --step 11       # Analysis

  # Run multiple steps
  python main.py --step 0 --step 1-4 --step 7
        """
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all steps in sequence'
    )
    
    parser.add_argument(
        '--step',
        action='append',
        dest='steps',
        choices=['0', '1-4', '7', '8', '10', '11'],
        help='Run specific step(s)'
    )
    
    args = parser.parse_args()
    
    if args.all:
        run_all_steps()
    elif args.steps:
        for step in args.steps:
            if step == '0':
                run_step_0()
            elif step == '1-4':
                run_step_1_4()
            elif step == '7':
                run_step_7()
            elif step == '8':
                run_step_8()
            elif step == '10':
                run_step_10()
            elif step == '11':
                run_step_11()
    else:
        parser.print_help()
        print("\nPlease specify --all or --step <step_number>")

if __name__ == "__main__":
    main()

