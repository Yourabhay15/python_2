#include<iostream>
using namespace std;    
int main() {    
    string s1 = "Hello LPU";    
    string s2 = "ll";    
    if (s1.find(s2) != string::npos) {    
        cout << "Found" << endl;    
    } else {    
        cout << "Not Found" << endl;    
    }    
    return 0;    
}