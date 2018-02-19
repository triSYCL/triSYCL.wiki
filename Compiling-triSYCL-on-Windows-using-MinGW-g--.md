# This is a guide to compile triSYCL on Windows using MinGW G++ compiler in Windows. 

## This is only for a quick start to start away easily with using SYCL and leveraging SYCL into your library.

 No Makefile/CMake hassle required.

## Pre-Requisites:

1. You will need the MinGW C/C++ compiler for this to get started. Get it from here: [MinGW for Windows](https://sourceforge.net/projects/mingw-w64/).

2. Download the BOOST library from here: [Boost](http://www.boost.org/). Download the zip file. Extract it somewhere in your project. Now, simply add the root folder as an environment variable as follows. Boost will help you out in many ways. 

    a. Open `Control Panel > System and Security > System > Advanced System Settings > Environment Variables`
    b. Under **System Variables**, select New and then give the **Variable name** as "BOOST_ROOT" and *Variable value*     as the path where you extracted the Boost zip file.
    c. Open cmd and test `echo %BOOST_ROOT%`

3. Now simply clone this repository and then similar to **Step 2a** put the repository path as a new Environment Variable: "TRISYCL_ROOT"

## Using triSYCL:

With all the above configurations done. Simply create a new C++ file: "parallel_matrix_add.cc" and copy the code below:

```
#include <CL/sycl.hpp>
#include <iostream>

using namespace cl::sycl;

// Size of the matrices
constexpr size_t N = 2000;
constexpr size_t M = 3000;

int main() {

  // Create a queue to work on
  queue q;

  // Create some 2D buffers of N*M floats for our matrices
  buffer<float, 2> a { { N, M } };
  buffer<float, 2> b { { N, M } };
  buffer<float, 2> c { { N, M } };

  // Launch a first asynchronous kernel to initialize a
  q.submit([&] (handler &cgh) {
      // The kernel writes a, so get a write accessor on it
      auto A = a.get_access<access::mode::write>(cgh);

      // Enqueue a parallel kernel iterating on a N*M 2D iteration space
      cgh.parallel_for<class init_a>({ N, M },
                                     [=] (id<2> index) {
                                       A[index] = index[0]*2 + index[1];
                                     });
    });

  // Launch an asynchronous kernel to initialize b
  q.submit([&] (handler &cgh) {
      // The kernel writes b, so get a write accessor on it
      auto B = b.get_access<access::mode::write>(cgh);
      /* From the access pattern above, the SYCL runtime detects this
         command group is independent from the first one and can be
         scheduled independently */

      // Enqueue a parallel kernel iterating on a N*M 2D iteration space
      cgh.parallel_for<class init_b>({ N, M },
                                     [=] (id<2> index) {
                                       B[index] = index[0]*2014 + index[1]*42;
                                     });
    });

  // Launch an asynchronous kernel to compute matrix addition c = a + b
    q.submit([&] (handler &cgh) {
        // In the kernel a and b are read, but c is written
        auto A = a.get_access<access::mode::read>(cgh);
        auto B = b.get_access<access::mode::read>(cgh);
        auto C = c.get_access<access::mode::write>(cgh);
        // From these accessors, the SYCL runtime will ensure that when
        // this kernel is run, the kernels computing a and b completed

        // Enqueue a parallel kernel iterating on a N*M 2D iteration space
        cgh.parallel_for<class matrix_add>({ N, M },
                                           [=] (id<2> index) {
                                             C[index] = A[index] + B[index];
                                           });
      });

    /* Request an accessor to read c from the host-side. The SYCL runtime
       ensures that c is ready when the accessor is returned */
    auto C = c.get_access<access::mode::read>();
    std::cout << std::endl << "Result:" << std::endl;
    for (size_t i = 0; i < N; i++)
      for (size_t j = 0; j < M; j++)
        // Compare the result to the analytic value
        if (C[i][j] != i*(2 + 2014) + j*(1 + 42)) {
          std::cout << "Wrong value " << C[i][j] << " on element "
                    << i << ' ' << j << std::endl;
          exit(-1);
        }

  std::cout << "Accurate computation!" << std::endl;
  return 0;
}

```

Save the file. Now compile the file using MinGW compiler with the following command in the command line:

```
g++ parallel_matrix_add.cc -std=c++17 -Wno-write-strings -w -I"%TRISYCL_ROOT%include" -I"%BOOST_ROOT%" -L "%BOOST_ROOT%\libs" -o parallel_matrix_add.exe 
```

You get a new file named: `parallel_matrix_add.exe`. Simply run ".\parallel_matrix_add" in the command line. You should get the following output:

```
Result:
Accurate computation!
```

## Tips for faster Development cycle:

If you are developing on C++ or any other programming environment, **nodemon** can be of great help to you. It automatically watches your files/folders and lets executes a command. To get started with nodemon and leverage faster development cycles, use the following Steps:

1. Install [NodeJS](https://nodejs.org/en/)
2. Install **nodemon** using your command line using the following command: `npm install --global nodemon@1.14.8`. Latest version seems to have some problems with different file extensions.
3. Now in your project directory where you kept your **parallel_matrix_add.cc** program add a new file named **syclbuild.bat** and edit the contents as follows:
```
@echo off
set filename=%1
g++ %filename%.cc -std=c++17 -Wno-write-strings -w -I"%TRISYCL_ROOT%include" -I"%BOOST_ROOT%" -L "%BOOST_ROOT%\libs" -o %filename%.exe 
``` 
4. Next also create another file called **syclmon.bat** and then add the following code:
```
@echo off
set filename=%1
cls
nodemon --watch %filename%.cc --exec "cls && syclbuild %filename% && %filename%.exe"
```
5. Simply run your new program with the following command:
```
> syclmon parallel_matrix_add
```

This will watch for any changes in the file, compile it and execute it. Try it today! You will like it for sure.