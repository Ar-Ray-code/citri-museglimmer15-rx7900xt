#ifndef PRIVATE_WORDS_GLSL
#define PRIVATE_WORDS_GLSL
#ifndef WEIGHT_BINDING
#define WEIGHT_BINDING 0
#endif
// Weights and the K/V cache always belong to the current layer group,
// unless bound from another group on the same device (e.g. shared output head).
layout(binding=WEIGHT_BINDING,std430) readonly buffer PrivateWords { uint private_words[]; };
#endif
