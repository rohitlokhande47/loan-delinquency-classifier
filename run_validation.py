#!/usr/bin/env python3

import sys
sys.path.insert(0, '/Users/rohitlokhande/Desktop/prowess')

from hackathon_solution import LoanClassificationModel

# Run pipeline with validation data
model = LoanClassificationModel(
    data_path='/Users/rohitlokhande/Desktop/prowess/Main_Data.csv'
)

model.run_pipeline(validation_path='/Users/rohitlokhande/Desktop/prowess/Validation_Data.csv')

print("\n" + "="*60)
print("✅ VALIDATION PREDICTIONS GENERATED!")
print("="*60)
