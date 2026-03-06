from pydantic import BaseModel, Field

class DiabetesPredictionInput(BaseModel):
    Age: int = Field(..., description="Age group of the individual")
    Gender: int = Field(..., description="Gender of the individual")
    Family_Diabetes: int = Field(..., description="History of diabetes in the family (yes/no)")
    highBP: int = Field(..., description="High blood pressure (yes/no)")
    PhysicallyActive: int = Field(..., description="Level of physical activity")
    BMI: float = Field(..., description="Body Mass Index")
    Smoking: int = Field(..., description="Smoking status (yes/no)")
    Alcohol: int = Field(..., description="Alcohol consumption (yes/no)")
    Sleep: int = Field(..., description="Average hours of sleep per day")
    SoundSleep: int = Field(..., description="Quality of sleep")
    RegularMedicine: int = Field(..., description="Regular medicine (yes/no)")
    JunkFood: int = Field(..., description="Frequency of consuming junk food")
    Stress: int = Field(..., description="Level of stress")
    BPLevel: int = Field(..., description="Blood pressure level")
    Pregancies: float = Field(..., description="Number of pregnancies")
    Pdiabetes: int = Field(..., description="Diabetes during pregnancy")
    UriationFreq: int = Field(..., description="Frequency of urination")
    model_type: str = Field(default="dl", description="Model to use: 'rf', 'xgb', or 'dl'")

class DiabetesPredictionOutput(BaseModel):
    prediction: int = Field(..., description="1 for Diabetic, 0 for Non-Diabetic")
    probability: float = Field(..., description="Probability of being diabetic")
    message: str = Field(..., description="Human-readable message")
    model_used: str = Field(default="dl", description="Which model was used for prediction")
