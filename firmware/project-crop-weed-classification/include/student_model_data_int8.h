#ifndef STUDENT_MODEL_DATA_INT8_H_
#define STUDENT_MODEL_DATA_INT8_H_

// TF Lite for Microcontrollers - gerado por convert_tflite.py, nao editar
// Entrada: 96x96x3 uint8 RGB 0-255 | Saida: 10 logits uint8

extern const unsigned char student_model_data_int8[];
extern const unsigned int  student_model_data_int8_len;

constexpr int kModelInputWidth  = 96;
constexpr int kModelInputHeight = 96;
constexpr int kModelNumClasses  = 10;
static const char* const kModelClassNames[kModelNumClasses] = {"Maize", "Sugar beet", "Soy", "Sunflower", "Potato", "Pea", "Bean", "Pumpkin", "Weed", "Soil"};

#endif  // STUDENT_MODEL_DATA_INT8_H_
