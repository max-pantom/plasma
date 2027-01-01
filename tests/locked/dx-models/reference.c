// Expand one GGUF in place in a private scratch directory. The compressed
// bytes stay in RAM so the largest file on disk is the F32 reference alone.
#include "ggml.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    struct gguf_init_params opt={.no_alloc=true};
    struct gguf_context *src=gguf_init_from_file(argv[1],opt), *dst=gguf_init_from_file(argv[1],opt);
    if (!src || !dst) return 1;
    FILE *file=fopen(argv[1],"rb");
    if (!file || fseek(file,0,SEEK_END)) return 1;
    long n=ftell(file);
    rewind(file);
    unsigned char *bytes=malloc(n);
    if (n<=0 || !bytes || fread(bytes,1,n,file)!=n) return 1;
    fclose(file);
    for (int i=0;i<gguf_get_n_tensors(src);i++)
        gguf_set_tensor_type(dst,gguf_get_tensor_name(src,i),GGML_TYPE_F32);
    if (!gguf_write_to_file(dst,argv[1],true)) return 1;
    file=fopen(argv[1],"r+b");
    if (!file || fseek(file,0,SEEK_END)) return 1;
    long start=ftell(file);
    for (int i=0;i<gguf_get_n_tensors(src);i++) {
        size_t pos=gguf_get_data_offset(src)+gguf_get_tensor_offset(src,i);
        size_t size=gguf_get_tensor_size(dst,i);
        enum ggml_type type=gguf_get_tensor_type(src,i);
        if (pos+gguf_get_tensor_size(src,i)>(size_t)n || size%4 || ggml_row_size(type,size/4)!=gguf_get_tensor_size(src,i)) return 1;
        float *values=malloc(size);
        if (!values) return 1;
        if (type==GGML_TYPE_F32) memcpy(values,bytes+pos,size);
        else ggml_get_type_traits(type)->to_float(bytes+pos,values,size/4);
        if (fseek(file,start+gguf_get_tensor_offset(dst,i),SEEK_SET) || fwrite(values,1,size,file)!=size) return 1;
        free(values);
    }
    return fclose(file)!=0;
}
