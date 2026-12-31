// espeak-ng 1.53.0 uses __has_include_next, which Microsoft's compiler doesn't
// have and refuses from 14.52 on. This is upstream's own fix, made after 1.53.0:
// it can go when espeak-ng is next updated.
#define __has_include_next(header) 0
