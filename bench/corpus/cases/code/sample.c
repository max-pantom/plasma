#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct node { int key; struct node *next; } node_t;

static node_t *push(node_t *head, int key) {
    node_t *n = malloc(sizeof *n);
    if (!n) { perror("malloc"); exit(1); }
    n->key = key; n->next = head;
    return n;
}

int main(int argc, char **argv) {
    node_t *list = NULL;
    for (int i = 1; i < argc; i++) list = push(list, atoi(argv[i]));
    for (node_t *p = list; p; p = p->next) printf("%d%s", p->key, p->next ? ", " : "\n");
    return 0;
}
