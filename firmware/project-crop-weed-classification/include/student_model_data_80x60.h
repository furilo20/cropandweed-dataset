#ifndef STUDENT_MODEL_DATA_80X60_H_
#define STUDENT_MODEL_DATA_80X60_H_

// TF Lite for Microcontrollers - gerado por convert_tflite.py, nao editar
// Entrada: 60x80x3 uint8 RGB 0-255 | Saida: 10 logits uint8

extern const unsigned char student_model_data_80x60[];
extern const unsigned int  student_model_data_80x60_len;

constexpr int kModelInputWidth  = 80;
constexpr int kModelInputHeight = 60;
constexpr int kModelNumClasses  = 10;
static const char* const kModelClassNames[kModelNumClasses] = {"Maize", "Sugar beet", "Soy", "Sunflower", "Potato", "Pea", "Bean", "Pumpkin", "Weed", "Soil"};

#endif  // STUDENT_MODEL_DATA_80X60_H_
