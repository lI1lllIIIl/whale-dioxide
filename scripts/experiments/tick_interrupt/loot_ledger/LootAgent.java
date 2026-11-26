package aimc.loot;

import java.lang.instrument.ClassFileTransformer;
import java.lang.instrument.Instrumentation;
import java.nio.file.Path;
import java.security.ProtectionDomain;
import java.util.Set;
import java.util.jar.JarFile;
import jdk.internal.org.objectweb.asm.ClassReader;
import jdk.internal.org.objectweb.asm.ClassVisitor;
import jdk.internal.org.objectweb.asm.ClassWriter;
import jdk.internal.org.objectweb.asm.MethodVisitor;
import jdk.internal.org.objectweb.asm.Opcodes;

/** Hooks in Mojang's official 1.20.4 server. See the mapped names next to each call site. */
public final class LootAgent {
    public static void premain(String path, Instrumentation tools) throws Exception {
        Path jar = Path.of(LootAgent.class.getProtectionDomain().getCodeSource().getLocation().toURI());
        // Vanilla's bundler uses a separate class loader. The hooks depend on the JDK only.
        tools.appendToBootstrapClassLoaderSearch(new JarFile(jar.toFile()));
        Ledger.open(Path.of(path));
        tools.addTransformer(new Hooks());
    }

    public static final class Hooks implements ClassFileTransformer, Opcodes {
        private static final Set<String> TYPES = Set.of("and", "cfi", "bml", "ccb", "cbu","net/minecraft/server/MinecraftServer");
        @Override
        public byte[] transform(Module mod, ClassLoader loader, String owner, Class<?> old,
                                ProtectionDomain domain, byte[] bytes) {
            if (!TYPES.contains(owner)) return null;
            ClassReader reader = new ClassReader(bytes);
            ClassWriter writer = new ClassWriter(reader, ClassWriter.COMPUTE_MAXS);
            reader.accept(new ClassVisitor(ASM8, writer) {
                @Override
                public MethodVisitor visitMethod(int access, String name, String desc, String sig, String[] errs) {
                    MethodVisitor m = super.visitMethod(access,name,desc,sig,errs);
                    String method = owner+"."+name+desc;
                    return new MethodVisitor(ASM8,m) {
                        void hook(String key, String args) {
                            mv.visitMethodInsn(INVOKESTATIC,"aimc/loot/Ledger",key,args,false);
                        }
                        void load(int slot) { mv.visitVarInsn(ALOAD,slot); }

                        @Override public void visitFieldInsn(int op,String src,String field,String type) {
                            super.visitFieldInsn(op,src,field,type);
                            // LivingEntity.die / Creeper.explodeCreeper: vanilla marks this entity dead.
                            if (op==PUTFIELD && field.equals("ba") && type.equals("Z")
                                && (method.equals("bml.a(Lbkt;)V") || method.equals("ccb.gh()V"))) {
                                load(0); hook("death","(Ljava/lang/Object;)V");
                            }
                        }
                        @Override public void visitMethodInsn(int op,String src,String callee,String type,boolean iface) {
                            // Wrap the virtual dropAllDeathLoot call, including any mob-specific override.
                            boolean drops=method.equals("bml.a(Lbkt;)V") && src.equals("bml")
                                && callee.equals("g") && type.equals("(Lbkt;)V");
                            if (drops) { load(0); hook("beginDrops","(Ljava/lang/Object;)V"); }
                            super.visitMethodInsn(op,src,callee,type,iface);
                            if (drops) hook("endDrops","()V");
                            // Inventory.add mutates the *actual* ground stack. Vanilla itself sends
                            // the old count in its take packet even when there was only room for part.
                            if (method.equals("cbu.b_(Lcfi;)V") && src.equals("cfh")
                                && callee.equals("e") && type.equals("(Lcmy;)Z")) {
                                load(0);load(1);load(2);mv.visitVarInsn(ILOAD,4);
                                hook("pickup","(Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;I)V");
                            }
                            // Vanilla 1.20.4 has deliberately fungible units after a ground merge.
                            // Keep distinct tracked sources separate on the ground so a later partial
                            // pickup is attributable. Same-source and ordinary merges retain vanilla rules.
                            if (method.equals("cbu.a(Lcbu;)V") && src.equals("cbu") && callee.equals("a")
                                && type.equals("(Lcmy;Lcmy;)Z")) {
                                load(0);load(1);hook("mayMerge","(ZLjava/lang/Object;Ljava/lang/Object;)Z");
                            }
                        }
                        @Override public void visitInsn(int op) {
                            // ServerLevel.addEntity is shared by summoned targets and actually spawned loot.
                            if (method.equals("and.j(Lblv;)Z") && op==IRETURN) {
                                mv.visitInsn(DUP);load(1);hook("added","(ZLjava/lang/Object;)V");
                            }
                            // Player.killedEntity awards Stats.ENTITY_KILLED for this exact victim.
                            // awardKillScore also counts an animal the player hit before a fatal fall.
                            if (method.equals("cfi.a(Land;Lbml;)Z") && op==IRETURN) {
                                load(0);load(2);hook("credited","(Ljava/lang/Object;Ljava/lang/Object;)V");
                            }
                            // Publish only after a whole server tick, including every generated stack.
                            if (method.equals("net/minecraft/server/MinecraftServer.a(Ljava/util/function/BooleanSupplier;)V") && op==RETURN)
                                hook("flush","()V");
                            super.visitInsn(op);
                        }
                    };
                }
            },0);
            return writer.toByteArray();
        }
    }
}
