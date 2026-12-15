/* pocl_llvm_apple.cc - kernels compiled by Apple's openclc, as clspv's IR

   Xcode compiles OpenCL C ahead of time with openclc into LLVM bitcode for a
   "gpu_64" target. Its IR is plain OpenCL IR with Apple's names for builtins
   and Apple's image and sampler types. This turns it into the IR clspv reads
   for the Metal GPU, or into IR that links with PoCL's CPU kernel library.

   Copyright (C) The MooGL Project

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

#include <cstring>
#include <map>
#include <string>

#include "pocl_llvm.h"
#include "pocl_llvm_api.h"

using namespace llvm;

namespace {

const char *ClspvDataLayout
    = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-"
      "v512:512-v1024:1024-n8:16:32:64-G1";

/* Apple leaves these unmangled */
const std::map<std::string, std::string> PlainBuiltins = {
  { "get_global_id", "_Z13get_global_idj" },
  { "get_local_id", "_Z12get_local_idj" },
  { "get_group_id", "_Z12get_group_idj" },
  { "get_global_size", "_Z15get_global_sizej" },
  { "get_local_size", "_Z14get_local_sizej" },
  { "get_num_groups", "_Z14get_num_groupsj" },
  { "get_global_offset", "_Z17get_global_offsetj" },
  { "get_work_dim", "_Z12get_work_dimv" },
  { "barrier", "_Z7barrierj" },
  { "mem_fence", "_Z9mem_fencej" },
  { "read_mem_fence", "_Z14read_mem_fencej" },
  { "write_mem_fence", "_Z15write_mem_fencej" },
};

struct ImageKind
{
  const char *Apple, *Clang;
  unsigned Dim, Arrayed;
};

/* Dim is SPIR-V's: 0 1D, 1 2D, 2 3D, 5 buffer */
const ImageKind ImageKinds[] = {
  { "_image1d_t", "ocl_image1d", 0, 0 },
  { "_image1d_array_t", "ocl_image1d_array", 0, 1 },
  { "_image1d_buffer_t", "ocl_image1d_buffer", 5, 0 },
  { "_image2d_t", "ocl_image2d", 1, 0 },
  { "_image2d_array_t", "ocl_image2d_array", 1, 1 },
  { "_image3d_t", "ocl_image3d", 2, 0 },
};

/* the name with its length, as in a mangled name */
std::string lengthed (const std::string &S)
{
  return std::to_string (S.size ()) + S;
}

/* _Z9__cl_sqrtf -> _Z4sqrtf; PVU3AS1i -> PU3AS1Vi, the order clang uses */
std::string fixMangling (StringRef N)
{
  auto P = PlainBuiltins.find (N.str ());
  if (P != PlainBuiltins.end ())
    return P->second;
  if (!N.starts_with ("_Z"))
    return N.str ();
  std::string S = N.str ();
  size_t I = 2, Len = 0;
  while (I < S.size () && isdigit (S[I]))
    Len = Len * 10 + (S[I++] - '0');
  std::string Name = S.substr (I, Len), Rest = S.substr (I + Len), Out;
  if (StringRef (Name).starts_with ("__cl_"))
    Name = Name.substr (5);
  for (size_t J = 0; J < Rest.size ();)
    {
      Out += Rest[J];
      if (Rest[J++] != 'P')
        continue;
      std::string AS, CV;
      while (J < Rest.size ())
        {
          if (Rest[J] == 'r' || Rest[J] == 'V' || Rest[J] == 'K')
            CV += Rest[J++];
          else if (Rest[J] == 'U' && Rest.compare (J + 2, 2, "AS") == 0)
            {
              AS = Rest.substr (J, 5);
              J += 5;
            }
          else
            break;
        }
      Out += AS;
      for (char C : std::string ("rVK"))
        if (CV.find (C) != std::string::npos)
          Out += C;
    }
  return "_Z" + lengthed (Name) + Out;
}

/* Apple's sampler bits to clang's */
unsigned clangSampler (unsigned Apple)
{
  static const unsigned Address[] = { 0, 4, 2, 6, 8 };
  return Address[(Apple & 7) < 5 ? Apple & 7 : 0] | ((Apple & 8) ? 1 : 0)
         | ((Apple & 16) ? 0x20 : 0x10);
}

std::string typeName (Type *T)
{
  if (T->isFloatTy ())
    return "float";
  if (T->isDoubleTy ())
    return "double";
  if (T->isHalfTy ())
    return "half";
  if (T->isIntegerTy (8))
    return "char";
  if (T->isIntegerTy (16))
    return "short";
  if (T->isIntegerTy (64))
    return "long";
  if (auto *V = dyn_cast<FixedVectorType> (T))
    return typeName (V->getElementType ()) + std::to_string (V->getNumElements ());
  return "int";
}

struct Arg
{
  std::string Kind; /* "image", "sampler" or "" */
  bool Write = false;
  const ImageKind *Image = nullptr;
};

class Translator
{
public:
  /* with Lib, for the CPU: PoCL's kernel library; without, for clspv */
  Translator (Module &M, std::string &Log, const Module *Lib = nullptr)
      : M (M), C (M.getContext ()), Log (Log), Lib (Lib),
        FuncCC (Lib ? CallingConv::C : CallingConv::SPIR_FUNC)
  {
  }

  bool run ()
  {
    std::vector<std::pair<Function *, MDNode *> > Kernels;
    if (NamedMDNode *K = M.getNamedMetadata ("opencl.kernels"))
      for (MDNode *N : K->operands ())
        if (auto *F = mdconst::dyn_extract_or_null<Function> (N->getOperand (0)))
          Kernels.push_back ({ F, N->getNumOperands () > 1
                                      ? dyn_cast<MDNode> (N->getOperand (1))
                                      : nullptr });
    if (Kernels.empty ())
      return fail ("no kernels in the bitcode");
    if (StringRef (M.getTargetTriple ().str ()).starts_with ("gpu_32"))
      widenSizeT ();
    if (auto *G = M.getGlobalVariable ("llvm.global.annotations"))
      G->eraseFromParent ();
    if (auto *K = M.getNamedMetadata ("opencl.kernels"))
      K->eraseFromParent ();
    if (Lib)
      {
        M.setTargetTriple (Lib->getTargetTriple ());
        M.setDataLayout (Lib->getDataLayout ());
        /* PoCL then takes address space 3 globals as local memory */
        M.getOrInsertNamedMetadata ("spirv.Source");
      }
    else
      {
        M.setTargetTriple (Triple ("spirv64-unknown-vulkan"));
        M.setDataLayout (ClspvDataLayout);
      }

    for (Function &F : M)
      {
        F.setCallingConv (FuncCC);
        if (F.isDeclaration ())
          F.setName (fixMangling (F.getName ()));
        if (F.getName () == "_Z7barrierj")
          F.addFnAttr (Attribute::Convergent);
      }
    for (auto &K : Kernels)
      if (!kernel (K.first, K.second))
        return false;
    for (Function &F : M)
      for (BasicBlock &BB : F)
        for (Instruction &I : BB)
          if (auto *CB = dyn_cast<CallBase> (&I))
            if (Function *Callee = CB->getCalledFunction ())
              {
                CB->setCallingConv (Callee->getCallingConv ());
                if (Callee->hasFnAttribute (Attribute::Convergent))
                  CB->addFnAttr (Attribute::Convergent);
              }
    for (Function &F : make_early_inc_range (M))
      if (F.isDeclaration () && F.use_empty ())
        F.eraseFromParent ();
    for (Function &F : M)
      for (const ImageKind &K : ImageKinds)
        if (F.getName ().contains ("AS1" + lengthed (K.Apple))
            || F.getName ().contains ("uSampler"))
          return fail ("images used outside a kernel's own body: "
                       + F.getName ().str ());
    return !Lib || toLibrary ();
  }

private:
  Module &M;
  LLVMContext &C;
  std::string &Log;
  const Module *Lib;
  CallingConv::ID FuncCC;

  /* The size_t parameter's offset in a mangled name, after the first Skip
     parameters, or npos. Only what vload and vstore take comes up. */
  static size_t paramAt (StringRef N, unsigned Skip)
  {
    size_t At = 2, Len = 0;
    while (At < N.size () && isdigit (N[At]))
      Len = Len * 10 + (N[At++] - '0');
    At += Len;
    for (unsigned I = 0; I < Skip && At < N.size (); I++)
      if (N.substr (At).starts_with ("Dv"))
        {
          At = N.find ('_', At) + 1;
          At += N[At] == 'D' ? 2 : 1;
        }
      else
        At += N[At] == 'D' ? 2 : 1;
    return At < N.size () && N[At] == 'j' ? At : StringRef::npos;
  }

  /* gpu_32 bitcode has a 32-bit size_t. Its calls to builtins that take or
     return one go to the 64-bit builtins, extended or truncated. */
  void widenSizeT ()
  {
    Type *I64 = Type::getInt64Ty (C);
    for (Function &F : make_early_inc_range (M))
      {
        if (!F.isDeclaration ())
          continue;
        StringRef N = F.getName ();
        std::string Name = N.str ();
        int Param = -1;
        bool Ret = PlainBuiltins.count (Name) && N != "get_work_dim"
                   && F.getReturnType ()->isIntegerTy (32);
        if (N.starts_with ("_Z") && (N.contains ("vload") || N.contains ("vstore")))
          {
            Param = N.contains ("vload") ? 0 : 1;
            size_t At = paramAt (N, Param);
            if (At == StringRef::npos)
              continue;
            Name[At] = 'm';
          }
        else if (!Ret)
          continue;
        std::vector<Type *> Params (F.getFunctionType ()->param_begin (),
                                    F.getFunctionType ()->param_end ());
        if (Param >= 0)
          Params[Param] = I64;
        Function *NF = Function::Create (
            FunctionType::get (Ret ? I64 : F.getReturnType (), Params, false),
            F.getLinkage (), Name + ".wide", &M);
        for (User *U : make_early_inc_range (F.users ()))
          {
            auto *CI = dyn_cast<CallInst> (U);
            if (!CI)
              continue;
            IRBuilder<> B (CI);
            std::vector<Value *> Args (CI->arg_begin (), CI->arg_end ());
            if (Param >= 0)
              Args[Param] = B.CreateZExt (Args[Param], I64);
            Value *V = B.CreateCall (NF, Args);
            if (Ret)
              V = B.CreateTrunc (V, F.getReturnType ());
            CI->replaceAllUsesWith (V);
            CI->eraseFromParent ();
          }
        F.eraseFromParent ();
        NF->setName (Name);
      }
  }

  bool fail (const std::string &S)
  {
    Log += "Apple bitcode: " + S + "\n";
    return false;
  }

  Type *imageType (const Arg &A)
  {
    if (Lib)
      return PointerType::get (C, 1);
    return TargetExtType::get (C, "spirv.Image", { Type::getVoidTy (C) },
                               { A.Image->Dim, 0, A.Image->Arrayed, 0, 0, 0,
                                 A.Write ? 1u : 0u });
  }

  Type *samplerType ()
  {
    return Lib ? (Type *)PointerType::get (C, 0)
               : TargetExtType::get (C, "spirv.Sampler");
  }

  std::vector<Arg> argKinds (Function *F, MDNode *Meta)
  {
    std::vector<Arg> Args (F->arg_size ());
    /* !{"apple.cl.arg_metadata", !{"image", "read"}, !{"sampler"}, ...} */
    for (unsigned I = 0; Meta && I + 1 < Meta->getNumOperands ()
                         && I < Args.size ();
         I++)
      {
        auto *N = dyn_cast<MDNode> (Meta->getOperand (I + 1));
        if (!N || N->getNumOperands () == 0)
          continue;
        auto *Kind = dyn_cast<MDString> (N->getOperand (0));
        if (!Kind)
          continue;
        if (Kind->getString () != "image" && Kind->getString () != "sampler")
          continue;
        Args[I].Kind = Kind->getString ().str ();
        if (Args[I].Kind == "image" && N->getNumOperands () > 1)
          if (auto *Acc = dyn_cast<MDString> (N->getOperand (1)))
            Args[I].Write = Acc->getString () == "write";
      }
    return Args;
  }

  /* the image kind from the first call that names it */
  const ImageKind *imageKind (Value *V)
  {
    for (User *U : V->users ())
      if (auto *CI = dyn_cast<CallInst> (U))
        if (Function *Callee = CI->getCalledFunction ())
          for (const ImageKind &K : ImageKinds)
            if (Callee->getName ().contains ("AS1" + lengthed (K.Apple)))
              return &K;
    return nullptr;
  }

  bool kernel (Function *F, MDNode *Meta)
  {
    std::vector<Arg> Args = argKinds (F, Meta);
    bool Retype = false;
    for (unsigned I = 0; I < Args.size (); I++)
      if (Args[I].Kind == "image")
        {
          Args[I].Image = imageKind (F->getArg (I));
          if (!Args[I].Image && !F->getArg (I)->use_empty ())
            return fail ("unknown image type in " + F->getName ().str ());
          if (!Args[I].Image)
            Args[I].Image = &ImageKinds[3];
          Retype = true;
        }
      else if (Args[I].Kind == "sampler")
        Retype = true;

    if (Retype)
      {
        std::vector<Type *> Params;
        for (unsigned I = 0; I < Args.size (); I++)
          Params.push_back (Args[I].Kind == "image"     ? imageType (Args[I])
                            : Args[I].Kind == "sampler" ? samplerType ()
                                                        : F->getArg (I)->getType ());
        Function *NF = Function::Create (
            FunctionType::get (F->getReturnType (), Params, false),
            F->getLinkage (), "", &M);
        NF->splice (NF->end (), F);
        for (unsigned I = 0; I < Args.size (); I++)
          {
            Argument *Old = F->getArg (I), *New = NF->getArg (I);
            New->setName (Old->getName ());
            if (Args[I].Kind.empty ())
              {
                Old->replaceAllUsesWith (New);
                continue;
              }
            for (User *U : make_early_inc_range (Old->users ()))
              {
                auto *CI = dyn_cast<CallInst> (U);
                if (!CI || !rewriteCall (CI, Args, NF))
                  return fail ("an image or sampler in " + F->getName ().str ()
                               + " goes somewhere other than a builtin");
              }
          }
        NF->takeName (F);
        F->eraseFromParent ();
        F = NF;
      }

    F->setCallingConv (Lib ? CallingConv::C : CallingConv::SPIR_KERNEL);
    SmallVector<Metadata *> AS, Acc, Ty, Qual;
    for (unsigned I = 0; I < Args.size (); I++)
      {
        Type *T = F->getArg (I)->getType ();
        unsigned Space = T->isPointerTy () ? T->getPointerAddressSpace ()
                         : Args[I].Kind == "image" ? 1
                                                    : 0;
        std::string Name = Args[I].Kind == "image"
                               ? std::string (Args[I].Image->Apple + 1)
                           : Args[I].Kind == "sampler" ? "sampler_t"
                           : T->isPointerTy ()         ? "void*"
                                                       : typeName (T);
        AS.push_back (ConstantAsMetadata::get (
            ConstantInt::get (Type::getInt32Ty (C), Space)));
        Acc.push_back (MDString::get (
            C, Args[I].Kind != "image" ? "none"
               : Args[I].Write        ? "write_only"
                                      : "read_only"));
        Ty.push_back (MDString::get (C, Name));
        Qual.push_back (MDString::get (C, ""));
      }
    F->setMetadata ("kernel_arg_addr_space", MDNode::get (C, AS));
    F->setMetadata ("kernel_arg_access_qual", MDNode::get (C, Acc));
    F->setMetadata ("kernel_arg_type", MDNode::get (C, Ty));
    F->setMetadata ("kernel_arg_base_type", MDNode::get (C, Ty));
    F->setMetadata ("kernel_arg_type_qual", MDNode::get (C, Qual));
    return true;
  }

  /* a call to an image builtin, given the kernel's retyped arguments */
  bool rewriteCall (CallInst *CI, const std::vector<Arg> &Args, Function *NF)
  {
    Function *Callee = CI->getCalledFunction ();
    if (!Callee || !Callee->isDeclaration ())
      return false;
    std::string Name = Callee->getName ().str ();
    std::vector<Value *> Ops;
    std::vector<Type *> Types;
    for (unsigned I = 0; I < CI->arg_size (); I++)
      {
        Value *V = CI->getArgOperand (I);
        auto *A = dyn_cast<Argument> (V);
        if (A && A->getParent () != NF && !Args[A->getArgNo ()].Kind.empty ())
          {
            const Arg &K = Args[A->getArgNo ()];
            Argument *New = NF->getArg (A->getArgNo ());
            if (K.Kind == "image")
              {
                std::string From = "PU3AS1" + lengthed (K.Image->Apple);
                size_t At = Name.find (From);
                if (At == std::string::npos)
                  return false;
                Name.replace (At, From.size (),
                              lengthed (std::string (K.Image->Clang)
                                        + (K.Write ? "_wo" : "_ro")));
              }
            Ops.push_back (New);
          }
        else if (Name.find ("uSampler") != std::string::npos && I == 1)
          {
            auto *Lit = dyn_cast<ConstantInt> (V);
            if (!Lit)
              return false;
            /* a literal sampler, as clang makes it */
            FunctionCallee Init = M.getOrInsertFunction (
                "__translate_sampler_initializer",
                FunctionType::get (samplerType (), { Type::getInt32Ty (C) },
                                   false));
            cast<Function> (Init.getCallee ())
                ->setCallingConv (FuncCC);
            CallInst *S = CallInst::Create (
                Init,
                { ConstantInt::get (Type::getInt32Ty (C),
                                    clangSampler (Lit->getZExtValue ())) },
                "", CI->getIterator ());
            S->setCallingConv (FuncCC);
            Ops.push_back (S);
          }
        else
          Ops.push_back (V);
        Types.push_back (Ops.back ()->getType ());
      }
    size_t At = Name.find ("uSampler");
    if (At != std::string::npos)
      Name.replace (At, 8, "11ocl_sampler");
    FunctionCallee New = M.getOrInsertFunction (
        Name, FunctionType::get (CI->getType (), Types, false));
    auto *NewF = cast<Function> (New.getCallee ());
    NewF->setCallingConv (FuncCC);
    CallInst *NC = CallInst::Create (New, Ops, "", CI->getIterator ());
    NC->setCallingConv (FuncCC);
    NC->takeName (CI);
    CI->replaceAllUsesWith (NC);
    CI->eraseFromParent ();
    return true;
  }

  /* PoCL's CPU library spells builtins _cl_name, with clang's names for the
     address spaces, private included: PU3AS1f -> PU8CLglobalf */
  static std::string cpuSpaces (const std::string &Rest)
  {
    static const char *Spaces[] = { "U9CLprivate", "U8CLglobal",
                                    "U10CLconstant", "U7CLlocal",
                                    "U9CLgeneric" };
    std::string Out;
    for (size_t J = 0; J < Rest.size ();)
      {
        if (isdigit (Rest[J]))
          {
            size_t Len = 0, K = J;
            while (K < Rest.size () && isdigit (Rest[K]))
              Len = Len * 10 + (Rest[K++] - '0');
            Out += Rest.substr (J, K - J + Len);
            J = K + Len;
            continue;
          }
        Out += Rest[J];
        if (Rest[J++] != 'P')
          continue;
        if (Rest.compare (J, 3, "U3A") == 0 && J + 4 < Rest.size ()
            && Rest[J + 4] >= '0' && Rest[J + 4] <= '4')
          {
            Out += Spaces[Rest[J + 4] - '0'];
            J += 5;
          }
        else
          Out += Spaces[0];
      }
    return Out;
  }

  Function *libraryFunction (StringRef Name)
  {
    if (Function *F = Lib->getFunction (Name))
      if (!F->isDeclaration ())
        return const_cast<Function *> (F);
    if (!Name.starts_with ("_Z"))
      return nullptr;
    size_t I = 2, Len = 0;
    while (I < Name.size () && isdigit (Name[I]))
      Len = Len * 10 + (Name[I++] - '0');
    std::string Base = Name.substr (I, Len).str (),
                Rest = Name.substr (I + Len).str ();
    for (const std::string &B : { Base, "_cl_" + Base })
      for (const std::string &R : { Rest, cpuSpaces (Rest) })
        {
          const Function *F = Lib->getFunction ("_Z" + lengthed (B) + R);
          if (F && !F->isDeclaration ())
            return const_cast<Function *> (F);
        }
    return nullptr;
  }

  /* calls to the library's functions, which take wide vectors and return
     them through pointers, as the CPU's calling convention has it */
  bool toLibrary ()
  {
    std::vector<Function *> Decls;
    for (Function &F : M)
      if (F.isDeclaration () && !F.isIntrinsic () && !F.use_empty ()
          && F.getName () != "__translate_sampler_initializer")
        Decls.push_back (&F);
    for (Function *FP : Decls)
      {
        Function &F = *FP;
        Function *LF = libraryFunction (F.getName ());
        if (!LF)
          return fail ("no CPU builtin for " + F.getName ().str ());
        if (LF->getName () == F.getName ()
            && LF->getFunctionType () == F.getFunctionType ())
          continue;
        /* the library's name for it, free of this declaration */
        std::string Name = LF->getName ().str ();
        if (F.getName () == Name)
          F.setName (Name + ".apple");
        FunctionCallee Decl
            = M.getOrInsertFunction (Name, LF->getFunctionType ());
        bool Sret = LF->hasParamAttribute (0, Attribute::StructRet);
        for (User *U : make_early_inc_range (F.users ()))
          {
            auto *CI = dyn_cast<CallInst> (U);
            if (!CI)
              return fail ("odd use of " + F.getName ().str ());
            IRBuilder<> B (CI);
            IRBuilder<> Entry (&*CI->getFunction ()->getEntryBlock ()
                                    .getFirstInsertionPt ());
            std::vector<Value *> Ops;
            Value *Ret = nullptr;
            if (Sret)
              Ops.push_back (Ret = Entry.CreateAlloca (CI->getType ()));
            for (unsigned I = 0; I < CI->arg_size (); I++)
              {
                Value *V = CI->getArgOperand (I);
                Type *P = LF->getFunctionType ()->getParamType (Ops.size ());
                if (V->getType () == P)
                  Ops.push_back (V);
                else if (P->isPointerTy () && V->getType ()->isPointerTy ())
                  Ops.push_back (B.CreateAddrSpaceCast (V, P));
                else if (P->isPointerTy ())
                  {
                    Value *Tmp = Entry.CreateAlloca (V->getType ());
                    B.CreateStore (V, Tmp);
                    Ops.push_back (Tmp);
                  }
                else
                  return fail ("can't pass to " + LF->getName ().str ());
              }
            CallInst *NC = B.CreateCall (Decl, Ops);
            Value *R = NC;
            if (Sret)
              R = B.CreateLoad (CI->getType (), Ret);
            else if (R->getType () != CI->getType ())
              {
                if (!R->getType ()->isPointerTy ())
                  return fail ("can't take a result from "
                               + LF->getName ().str ());
                R = B.CreateAddrSpaceCast (R, CI->getType ());
              }
            CI->replaceAllUsesWith (R);
            CI->eraseFromParent ();
          }
        F.eraseFromParent ();
      }
    return true;
  }
};

} // namespace

/* openclc's bitcode wrapper; its cputype is -1 */
int
pocl_is_apple_bitcode (const char *bc, size_t size)
{
  uint32_t magic, cputype;

  if (size < 20)
    return 0;
  memcpy (&magic, bc, 4);
  memcpy (&cputype, bc + 16, 4);
  if (magic != 0x0B17C0DE || cputype != 0xFFFFFFFF)
    return 0;
  /* LLVM wraps other bitcode the same way, PoCL's own CPU kernels included */
  auto Triple = getBitcodeTargetTriple (
      MemoryBufferRef (StringRef (bc, size), ""));
  return Triple && StringRef (*Triple).starts_with ("gpu_");
}

static int
translate (LLVMContext &C, const Module *Lib, const char *bc, size_t size,
           char **out, size_t *out_size, std::string &Log)
{
  *out = NULL;
  *out_size = 0;

  auto Buf = MemoryBuffer::getMemBuffer (StringRef (bc, size), "", false);
  /* openclc's data layout is older than LLVM accepts; clspv sets its own */
  auto M = parseBitcodeFile (
      *Buf, C,
      ParserCallbacks ([] (StringRef, StringRef) -> std::optional<std::string> {
        return std::string ("");
      }));
  bool OK = false;
  if (!M)
    Log = "Apple bitcode: " + toString (M.takeError ()) + "\n";
  else if (!StringRef ((*M)->getTargetTriple ().str ()).starts_with ("gpu_"))
    Log = "Apple bitcode: built for " + (*M)->getTargetTriple ().str ()
          + ", not the GPU\n";
  else if (Translator (**M, Log, Lib).run ())
    {
      std::string Err;
      raw_string_ostream ES (Err);
      if (verifyModule (**M, &ES))
        {
          Log += "Apple bitcode: translated IR is invalid: " + Err + "\n";
          return -1;
        }
      SmallVector<char, 0> Data;
      raw_svector_ostream OS (Data);
      WriteBitcodeToFile (**M, OS);
      if ((*out = (char *)malloc (Data.size ())))
        {
          memcpy (*out, Data.data (), Data.size ());
          *out_size = Data.size ();
          OK = true;
        }
    }
  return OK ? 0 : -1;
}

int
pocl_llvm_apple_to_clspv (const char *bc, size_t size, char **out,
                          size_t *out_size, char **log)
{
  LLVMContext C;
  std::string Log;
  int e = translate (C, nullptr, bc, size, out, out_size, Log);

  *log = Log.empty () ? NULL : strdup (Log.c_str ());
  return e;
}

int
pocl_llvm_apple_to_device (cl_program program, unsigned device_i)
{
  cl_device_id device = program->devices[device_i];
  PoclLLVMContextData *Ctx
      = (PoclLLVMContextData *)program->context->llvm_context_data;
  PoclCompilerMutexGuard Guard (&Ctx->Lock);
  const Module *Lib = getKernelLibrary (device, Ctx);
  std::string Log;
  char *out;
  size_t out_size;

  if (!Lib)
    return CL_BUILD_PROGRAM_FAILURE;
  int e = translate (*Ctx->Context, Lib, (const char *)program->binaries[device_i],
                     program->binary_sizes[device_i], &out, &out_size, Log);
  if (!Log.empty ())
    pocl_append_to_buildlog (program, device_i, strdup (Log.c_str ()),
                             Log.size ());
  if (e)
    return CL_BUILD_PROGRAM_FAILURE;
  free (program->binaries[device_i]);
  program->binaries[device_i] = (unsigned char *)out;
  program->binary_sizes[device_i] = out_size;
  return CL_SUCCESS;
}
