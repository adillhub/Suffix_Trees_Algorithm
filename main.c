#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>  

#define ALPHABET_SIZE 128 

typedef struct TrieNode {
    struct TrieNode *children[ALPHABET_SIZE];
    int is_end; 
} TrieNode;

TrieNode* create_node() {
    TrieNode *node = (TrieNode*)malloc(sizeof(TrieNode));
    if (!node) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(1);
    }
    for (int i = 0; i < ALPHABET_SIZE; i++) {
        node->children[i] = NULL;
    }
    node->is_end = 0;
    return node;
}

void insert_suffix_serial(TrieNode *root, const char *text, int pos) {
    TrieNode *curr = root;
    int n = (int)strlen(text);
    for (int i = pos; i < n; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c >= ALPHABET_SIZE) {
            fprintf(stderr, "Character out of range: %c\n", c);
            exit(1);
        }
        if (curr->children[c] == NULL) {
            curr->children[c] = create_node();
        }
        curr = curr->children[c];
    }
    curr->is_end = 1;
}

TrieNode* build_suffix_trie_serial(const char *text) {
    TrieNode *root = create_node();
    int n = (int)strlen(text);
    for (int i = 0; i < n; i++) {
        insert_suffix_serial(root, text, i);
    }
    return root;
}

TrieNode* build_suffix_trie_parallel(const char *text, int num_threads) {
    TrieNode *root = create_node();
    int n = (int)strlen(text);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
    for (int pos = 0; pos < n; pos++) {
        TrieNode *curr = root;
        for (int i = pos; i < n; i++) {
            unsigned char c = (unsigned char)text[i];
            if (c >= ALPHABET_SIZE) {
                
                #pragma omp critical
                {
                    fprintf(stderr, "Character out of range: %c\n", c);
                }
                
                goto end_thread;
            }

            TrieNode *next;

            
            #pragma omp critical
            {
                if (curr->children[c] == NULL) {
                    curr->children[c] = create_node();
                }
                next = curr->children[c];
            }

            curr = next;
        }
        curr->is_end = 1; 

    end_thread:
        ;
    }

    return root;
}


void dfs_print(TrieNode *node, char *buffer, int depth) {
    if (node->is_end) {
        buffer[depth] = '\0';
        printf("Suffix: %s\n", buffer);
    }
    for (int c = 0; c < ALPHABET_SIZE; c++) {
        if (node->children[c]) {
            buffer[depth] = (char)c;
            dfs_print(node->children[c], buffer, depth + 1);
        }
    }
}


void free_trie(TrieNode *node) {
    if (!node) return;
    for (int i = 0; i < ALPHABET_SIZE; i++) {
        if (node->children[i]) {
            free_trie(node->children[i]);
        }
    }
    free(node);
}

int main() {
    char text[200000];  

    printf("Enter text (no spaces, end with newline): ");
    if (!fgets(text, sizeof(text), stdin)) {
        fprintf(stderr, "Failed to read input\n");
        return 1;
    }

    
    size_t len = strlen(text);
    if (len > 0 && text[len - 1] == '\n') {
        text[len - 1] = '\0';
        len--;
    }

    
    if (len + 1 < sizeof(text)) {
        text[len] = '#';
        text[len + 1] = '\0';
        len++;
    }

    int num_threads = omp_get_max_threads();
    printf("Using up to %d threads.\n", num_threads);

    
    double start_serial = omp_get_wtime();
    TrieNode *root_serial = build_suffix_trie_serial(text);
    double end_serial = omp_get_wtime();

    double time_serial = end_serial - start_serial;
    printf("\nSerial build time: %f seconds\n", time_serial);

    free_trie(root_serial);

 
    double start_parallel = omp_get_wtime();
    TrieNode *root_parallel = build_suffix_trie_parallel(text, num_threads);
    double end_parallel = omp_get_wtime();

    double time_parallel = end_parallel - start_parallel;
    printf("Parallel build time (%d threads): %f seconds\n", num_threads, time_parallel);

   
    if (time_parallel > 0.0) {
        double speedup = time_serial / time_parallel;
        printf("Speedup: %f\n", speedup);
    } else {
        printf("Parallel time too small to measure speedup reliably.\n");
    }

    free_trie(root_parallel);

    return 0;
}
