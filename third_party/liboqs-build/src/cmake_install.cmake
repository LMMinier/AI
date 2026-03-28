# Install script for directory: C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "C:/Users/mkeln/quantoniumos/third_party/_oqs")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set path to fallback-tool for dependency-resolution.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "C:/mingw64/bin/objdump.exe")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/common/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/frodokem/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/ntruprime/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/ntru/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/classic_mceliece/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/kyber/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/kem/ml_kem/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/ml_dsa/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/falcon/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/mayo/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/cross/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/uov/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/snova/cmake_install.cmake")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/sig/slh_dsa/cmake_install.cmake")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs" TYPE FILE FILES
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/liboqsConfig.cmake"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/liboqsConfigVersion.cmake"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/pkgconfig" TYPE FILE FILES "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/liboqs.pc")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE STATIC_LIBRARY OPTIONAL FILES "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/lib/liboqs.dll.a")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE SHARED_LIBRARY FILES "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/bin/liboqs.dll")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/liboqs.dll" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/liboqs.dll")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "C:/mingw64/bin/strip.exe" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/liboqs.dll")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs/liboqsTargets.cmake")
    file(DIFFERENT _cmake_export_file_changed FILES
         "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs/liboqsTargets.cmake"
         "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/CMakeFiles/Export/c7e97583fbc7c9ca02085e7795e05761/liboqsTargets.cmake")
    if(_cmake_export_file_changed)
      file(GLOB _cmake_old_config_files "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs/liboqsTargets-*.cmake")
      if(_cmake_old_config_files)
        string(REPLACE ";" ", " _cmake_old_config_files_text "${_cmake_old_config_files}")
        message(STATUS "Old export file \"$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs/liboqsTargets.cmake\" will be replaced.  Removing files [${_cmake_old_config_files_text}].")
        unset(_cmake_old_config_files_text)
        file(REMOVE ${_cmake_old_config_files})
      endif()
      unset(_cmake_old_config_files)
    endif()
    unset(_cmake_export_file_changed)
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs" TYPE FILE FILES "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/CMakeFiles/Export/c7e97583fbc7c9ca02085e7795e05761/liboqsTargets.cmake")
  if(CMAKE_INSTALL_CONFIG_NAME MATCHES "^([Rr][Ee][Ll][Ee][Aa][Ss][Ee])$")
    file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/liboqs" TYPE FILE FILES "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/CMakeFiles/Export/c7e97583fbc7c9ca02085e7795e05761/liboqsTargets-release.cmake")
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/oqs" TYPE FILE FILES
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/oqs.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/aes/aes_ops.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/common.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/rand/rand.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/sha2/sha2_ops.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/sha3/sha3_ops.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/common/sha3/sha3x4_ops.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/kem.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/sig.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig_stfl/sig_stfl.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/frodokem/kem_frodokem.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/ntruprime/kem_ntruprime.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/ntru/kem_ntru.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/classic_mceliece/kem_classic_mceliece.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/kyber/kem_kyber.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/kem/ml_kem/kem_ml_kem.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/ml_dsa/sig_ml_dsa.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/falcon/sig_falcon.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/mayo/sig_mayo.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/cross/sig_cross.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/uov/sig_uov.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/snova/sig_snova.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-src/src/sig/slh_dsa/sig_slh_dsa.h"
    "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/include/oqs/oqsconfig.h"
    )
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "C:/Users/mkeln/quantoniumos/third_party/liboqs-build/src/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
